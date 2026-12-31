# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Tuple

import torch
from executorch.extension.llm.modules.rope import hf_rope_qk
from torch import nn

from .config import MimiConfig
from .mimi import MimiDecoder
from .transformer import rope_inv_freq


def mimi_state_spec(
    cfg: MimiConfig, *, rope_offset: bool = True
) -> List[Tuple[str, Tuple[int, ...]]]:
    """Names and shapes of the streaming Mimi decoder state, in call order."""
    h, w, hd = cfg.mimi_heads, cfg.mimi_context, cfg.mimi_head_dim
    spec: List[Tuple[str, Tuple[int, ...]]] = [
        ("upsample_partial", (1, cfg.mimi_dim, cfg.upsample_stride))
    ]
    for i in range(cfg.mimi_layers):
        spec += [(f"k{i}", (1, h, w, hd)), (f"v{i}", (1, h, w, hd))]
    spec.append(("kv_seen", (1, 1, 1, w)))
    if rope_offset:
        spec.append(("rope_offset", (1,)))
    mult = 2 ** len(cfg.ratios)
    spec.append(("init_conv_prev", (1, cfg.mimi_hidden_dim, cfg.kernel_size - 1)))
    for j, ratio in enumerate(cfg.ratios, 1):
        c = mult * cfg.n_filters // 2
        spec += [
            (f"up{j}_partial", (1, c, ratio)),
            (f"res{j}_prev", (1, c, cfg.residual_kernel_size - 1)),
        ]
        mult //= 2
    spec.append(("final_conv_prev", (1, cfg.n_filters, cfg.last_kernel_size - 1)))
    return spec


def mimi_zero_state(cfg: MimiConfig) -> List[torch.Tensor]:
    return [torch.zeros(shape) for _, shape in mimi_state_spec(cfg)]


class MimiRoPE(nn.Module):
    uses_offset = True

    def __init__(self, cfg: MimiConfig):
        super().__init__()
        self.register_buffer(
            "inv_freq", rope_inv_freq(cfg.mimi_head_dim, cfg.mimi_max_period)
        )
        self.register_buffer(
            "steps", torch.arange(cfg.upsample_stride, dtype=torch.float32)[None]
        )

    def forward(self, q, k, k_state, positions):
        """Return rotated queries, attention keys, and keys to cache."""
        q, k = hf_rope_qk(q, k, positions, self.inv_freq, unsqueeze_dim=2)
        _, t, h, hd = q.shape
        q, k = q.reshape(t, h, hd), k.reshape(t, h, hd)
        keys = torch.cat([k_state.reshape(h, -1, hd), k.permute(1, 0, 2)], 1)
        return q, keys, keys


class MimiDecodeStep(nn.Module):
    """Decode one latent f32[1, 1, latent_dim] to PCM f32[1, 1, frame_samples].
    Start with mimi_zero_state(cfg). The remaining outputs are the next call's
    state inputs, in mimi_state_spec order.
    """

    def __init__(
        self, mimi: MimiDecoder, *, emb_mean: torch.Tensor, emb_std: torch.Tensor
    ):
        super().__init__()
        if mimi.rope_layout != "half_split":
            raise ValueError("Call to_half_split_rope() before exporting")
        cfg = mimi.cfg
        self.cfg = cfg
        for name, value in (("emb_std", emb_std), ("emb_mean", emb_mean)):
            if isinstance(value, nn.Parameter):
                self.register_parameter(name, value)
            else:
                self.register_buffer(name, value)
        self.quantizer = mimi.quantizer
        self.upsample = mimi.upsample
        self.transformer_input_proj = mimi.decoder_transformer.input_proj
        # CUDA shares weights by name, so this must differ from FlowLMStep.layers.
        self.transformer_layers = mimi.decoder_transformer.transformer.layers
        self.decoder = mimi.decoder.model
        t, w = cfg.upsample_stride, cfg.mimi_context
        self.rope = MimiRoPE(cfg)
        i, j = torch.arange(t)[:, None], torch.arange(w + t)[None, :]
        left = j > i if cfg.context_includes_current else j >= i
        band = torch.where(left & (j <= i + w), 0.0, -1.0e30)
        self.register_buffer("band", band)
        self.register_buffer("ones_seen", torch.ones(1, 1, 1, t))

    def _attention(self, layer, x, k_state, v_state, seen_all, positions):
        cfg = self.cfg
        t, w, h, hd, d = (
            cfg.upsample_stride,
            cfg.mimi_context,
            cfg.mimi_heads,
            cfg.mimi_head_dim,
            cfg.mimi_hidden_dim,
        )
        qkv = layer.self_attn.in_proj(layer.norm1(x))
        q = qkv[:, :d].reshape(1, t, h, hd)
        k = qkv[:, d : 2 * d].reshape(1, t, h, hd)
        v = qkv[:, 2 * d :].reshape(t, h, hd)
        q, attended_keys, keys = self.rope(q, k, k_state, positions)
        values = torch.cat([v_state.reshape(h, w, hd), v.permute(1, 0, 2)], 1)
        mask = self.band + (seen_all.reshape(1, w + t) - 1.0) * 1.0e30
        scores = torch.bmm(q.permute(1, 0, 2), attended_keys.transpose(1, 2)) * (
            hd**-0.5
        )
        probs = torch.softmax(scores + mask, -1)
        o = torch.bmm(probs, values).permute(1, 0, 2).reshape(t, d)
        x = x + layer.layer_scale_1(layer.self_attn.out_proj(o))
        x = layer.feed_forward(x)
        return (
            x,
            keys[:, t:].reshape(1, h, w, hd),
            values[:, t:].reshape(1, h, w, hd),
        )

    def forward(self, latent: torch.Tensor, *state: torch.Tensor):
        cfg = self.cfg
        n_layers, t = cfg.mimi_layers, cfg.upsample_stride
        state = list(state)
        up_partial = state[0]
        kv = state[1 : 1 + 2 * n_layers]
        seen = state[1 + 2 * n_layers]
        convs = state[2 + 2 * n_layers :]
        positions = self.rope.steps
        next_offset = ()
        if self.rope.uses_offset:
            offset = convs.pop(0)
            positions = positions + offset
            next_offset = (offset + float(t),)

        x = latent * self.emb_std + self.emb_mean
        x = self.quantizer.output_proj(x.transpose(1, 2))
        x, up_partial = self.upsample(x, up_partial)

        seen_all = torch.cat([seen, self.ones_seen], 3)
        x = self.transformer_input_proj(x.reshape(cfg.mimi_dim, t).transpose(0, 1))
        new_kv = []
        for i, layer in enumerate(self.transformer_layers):
            x, k, v = self._attention(
                layer, x, kv[2 * i], kv[2 * i + 1], seen_all, positions
            )
            new_kv += [k, v]
        x = x.transpose(0, 1).reshape(1, cfg.mimi_hidden_dim, t)

        m = self.decoder
        new_convs = []
        x, c = m[0](x, convs[0])
        new_convs.append(c)
        for j in range(len(cfg.ratios)):
            elu, up, res = m[1 + 3 * j], m[2 + 3 * j], m[3 + 3 * j]
            x, p = up(elu(x), convs[1 + 2 * j])
            x, r = res(x, convs[2 + 2 * j])
            new_convs += [p, r]
        pcm, c = m[-1](m[-2](x), convs[-1])
        new_convs.append(c)
        return (
            pcm,
            up_partial,
            *new_kv,
            seen_all[..., t:],
            *next_offset,
            *new_convs,
        )


class MimiState(nn.Module):
    def __init__(self, step: MimiDecodeStep):
        super().__init__()
        for name, shape in mimi_state_spec(step.cfg, rope_offset=step.rope.uses_offset):
            self.register_buffer(name, torch.zeros(shape), persistent=False)


class StatefulMimiDecode(nn.Module):
    """Decode latent f32[1, 1, latent_dim] to PCM f32[1, 1, frame_samples].
    State persists between calls. Pass reset f32[1] with 1 to start a new
    utterance or 0 to continue.
    """

    def __init__(self, step: MimiDecodeStep):
        super().__init__()
        self.cfg = step.cfg
        self.step = step
        self.state = MimiState(step)

    def forward(self, latent: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        keep = 1.0 - reset
        pcm, *new_state = self.step(latent, *(s * keep for s in self.state.buffers()))
        for buf, value in zip(self.state.buffers(), new_state):
            buf.copy_(value)
        return pcm
