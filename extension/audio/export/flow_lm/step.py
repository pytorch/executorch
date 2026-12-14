# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from executorch.extension.llm.modules.rope import hf_rope, hf_rope_qk
from torch import nn

from ..components.transformer import rope_inv_freq
from .model import FlowLMModel

ATTENTION_IMPLS = ("custom_sdpa", "sdpa")


class FlowLMStep(nn.Module):
    """forward(embeds f32[1, S, D], input_pos i64[1], noise f32[1, latent_dim])
    -> latent f32[1, latent_dim], eos_logit f32[1, 1], next_embeds f32[1, 1, D]

    Writes KV cache positions [input_pos, input_pos + S) and attends causally
    over [0, input_pos + S). The head runs on the last position:
    eos_logit = out_eos(h), latent = noise + flow_net(h, noise) (one flow step)
    and next_embeds = input_linear(latent) + conditions, the next step's input.
    Prompt calls (voice, then text) ignore the outputs.

    attention selects how the KV cache is stored and attended:
      custom_sdpa  torch.ops.llama.sdpa_with_kv_cache (ExecuTorch CPU custom op;
                   Vulkan and WebGPU lower it to a fused kernel)
      sdpa         index_copy_ into the cache + F.scaled_dot_product_attention
                   with an explicit causal mask (AOTInductor, MLX)
    """

    def __init__(self, model: FlowLMModel, attention: str = "custom_sdpa"):
        super().__init__()
        if attention not in ATTENTION_IMPLS:
            raise ValueError(f"attention must be one of {ATTENTION_IMPLS}")
        if model.rope_layout != "half_split":
            raise ValueError("Call to_half_split_rope() before exporting")
        cfg, lm = model.cfg, model.flow_lm
        self.cfg, self.attention = cfg, attention
        self.layers = lm.transformer.layers
        self.out_norm, self.out_eos = lm.out_norm, lm.out_eos
        self.input_linear, self.flow_net = lm.input_linear, lm.flow_net
        with torch.no_grad():
            self.register_buffer("cond", lm.summed_conditions().clone())
            self.register_buffer("t_cond", lm.flow_net.lsd_time_condition().clone())
        self.register_buffer(
            "rope_inv_freq", rope_inv_freq(cfg.head_dim, cfg.max_period)
        )
        # Slicing FP32 positions avoids a runtime arange and cast on WebGPU.
        self.register_buffer(
            "rope_positions", torch.arange(cfg.max_context, dtype=torch.float32)
        )
        if attention == "custom_sdpa":
            from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

            shape = (1, cfg.max_context, cfg.num_heads, cfg.head_dim)
        else:
            shape = (1, cfg.num_heads, cfg.max_context, cfg.head_dim)
        for i in range(cfg.num_layers):
            self.register_buffer(f"k_cache_{i}", torch.zeros(shape), persistent=False)
            self.register_buffer(f"v_cache_{i}", torch.zeros(shape), persistent=False)

    def reset(self) -> None:
        for name, buf in self.named_buffers():
            if "_cache_" in name:
                buf.zero_()

    def _attend_custom(self, i, q, k, v, input_pos):
        cfg = self.cfg
        seq = q.shape[1]
        start = input_pos[0].item()
        torch._check(start >= 0)
        torch._check(start + seq <= cfg.max_context)
        pos = self.rope_positions.narrow(0, start, seq)
        q, k = hf_rope_qk(q, k, pos[None], self.rope_inv_freq, unsqueeze_dim=2)
        return torch.ops.llama.sdpa_with_kv_cache(
            q,
            k,
            v,
            getattr(self, f"k_cache_{i}"),
            getattr(self, f"v_cache_{i}"),
            start,
            seq,
            None,
            0.0,
            True,
            None,
        )

    def _positions_and_mask(self, input_pos, seq):
        pos = input_pos + torch.arange(seq, dtype=torch.long, device=input_pos.device)
        keys = torch.arange(self.cfg.max_context, dtype=torch.long, device=pos.device)
        return pos, torch.where(keys[None, :] <= pos[:, None], 0.0, float("-inf"))

    def _attend_sdpa(self, i, q, k, v, input_pos):
        pos, mask = self._positions_and_mask(input_pos, q.shape[1])
        q = hf_rope(q, pos[None], self.rope_inv_freq, unsqueeze_dim=2)
        k = hf_rope(k, pos[None], self.rope_inv_freq, unsqueeze_dim=2)
        k_cache, v_cache = getattr(self, f"k_cache_{i}"), getattr(self, f"v_cache_{i}")
        if self.attention == "custom_sdpa":
            k_cache, v_cache = k_cache.transpose(1, 2), v_cache.transpose(1, 2)
        k_cache.index_copy_(2, pos, k.transpose(1, 2))
        v_cache.index_copy_(2, pos, v.transpose(1, 2))
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_cache, v_cache, attn_mask=mask
        )
        return o.transpose(1, 2)

    def _output_heads(self, h, noise):
        eos_logit = self.out_eos(h)
        return noise + self.flow_net(h, noise, self.t_cond), eos_logit

    def forward(
        self, embeds: torch.Tensor, input_pos: torch.Tensor, noise: torch.Tensor
    ):
        cfg = self.cfg
        seq = embeds.shape[1]
        heads, hd, d = cfg.num_heads, cfg.head_dim, cfg.dim
        # The fused kernel uses runtime scratch memory. Eager reference calls use SDPA.
        attend = (
            self._attend_custom
            if self.attention == "custom_sdpa" and torch.compiler.is_compiling()
            else self._attend_sdpa
        )
        x = embeds
        for i, layer in enumerate(self.layers):
            qkv = layer.self_attn.in_proj(layer.norm1(x))
            q = qkv[..., :d].reshape(1, seq, heads, hd)
            k = qkv[..., d : 2 * d].reshape(1, seq, heads, hd)
            v = qkv[..., 2 * d :].reshape(1, seq, heads, hd)
            o = attend(i, q, k, v, input_pos)
            x = x + layer.self_attn.out_proj(o.reshape(1, seq, d))
            x = layer.feed_forward(x)
        h = self.out_norm(x[:, -1, :])
        latent, eos_logit = self._output_heads(h, noise)
        next_embeds = self.input_linear(latent).reshape(1, 1, d) + self.cond
        return latent, eos_logit, next_embeds
