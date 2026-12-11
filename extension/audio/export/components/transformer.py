# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch
from executorch.extension.llm.export.quant.convert import reorder_output_rows
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), 0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


class TransformerLayer(nn.Module):
    """Pre-norm transformer layer: attention (computed by the caller) and an
    erf-GELU feed-forward block, with optional layer scale (Mimi)."""

    def __init__(self, dim: int, ffn_dim: int, layer_scale: bool):
        super().__init__()
        self.self_attn = Attention(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.linear1 = nn.Linear(dim, ffn_dim, bias=False)
        self.linear2 = nn.Linear(ffn_dim, dim, bias=False)
        self.gelu = nn.GELU()
        if layer_scale:
            self.layer_scale_1 = LayerScale(dim)
            self.layer_scale_2 = LayerScale(dim)
        else:
            self.layer_scale_1 = nn.Identity()
            self.layer_scale_2 = nn.Identity()

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear2(self.gelu(self.linear1(self.norm2(x))))
        return x + self.layer_scale_2(h)


class Transformer(nn.Module):
    def __init__(self, n: int, dim: int, ffn_dim: int, layer_scale: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            TransformerLayer(dim, ffn_dim, layer_scale) for _ in range(n)
        )

    @torch.no_grad()
    def to_half_split_rope(self, num_heads: int) -> None:
        for layer in self.layers:
            projection = layer.self_attn.in_proj
            projection.weight = nn.Parameter(
                interleaved_to_half_split(projection.weight, num_heads),
                requires_grad=False,
            )


def rope_inv_freq(head_dim: int, max_period: float) -> torch.Tensor:
    half = head_dim // 2
    i = torch.arange(half, dtype=torch.float32)
    return 1.0 / torch.pow(torch.tensor(max_period, dtype=torch.float32), i / half)


def interleaved_to_half_split(in_proj: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Reorder the q and k rows of a fused [3D, D] in_proj weight from
    interleaved RoPE pairs (2i, 2i+1) to rotate-half pairs (i, i + head_dim/2).

    Phonon is trained with interleaved RoPE. Applying the same permutation to q
    and k leaves every q.k product unchanged, and rotate-half RoPE on the new
    layout equals interleaved RoPE on the old one, so the model's function is
    unchanged while the graph uses the common rotate-half form that backends
    fuse (for example Vulkan's apply_rotary_emb_hf).
    """
    dim = in_proj.shape[1]
    head_dim = dim // num_heads
    per_head = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])
    perm = torch.cat([h * head_dim + per_head for h in range(num_heads)])
    rows = torch.cat((perm, dim + perm, torch.arange(2 * dim, 3 * dim)))
    return reorder_output_rows(in_proj, rows)
