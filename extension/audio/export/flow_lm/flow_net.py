# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn


class TimeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.alpha


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freqs = nn.Parameter(torch.zeros(freq_dim // 2))
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            TimeRMSNorm(dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t * self.freqs
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], -1))


class AdaLNResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.in_ln = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = self.dim
        ada = self.adaLN_modulation(y)
        shift, scale, gate = ada[..., :d], ada[..., d : 2 * d], ada[..., 2 * d :]
        h = self.in_ln(x) * (scale + 1.0) + shift
        return x + gate * self.mlp(h)


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.dim = dim
        self.norm_final = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(dim, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ada = self.adaLN_modulation(y)
        shift, scale = ada[..., : self.dim], ada[..., self.dim :]
        return self.linear(self.norm_final(x) * (scale + 1.0) + shift)


class FlowNet(nn.Module):
    def __init__(
        self,
        dim: int,
        latent_dim: int,
        depth: int,
        *,
        condition_dim: int | None = None,
        drifting: bool = False,
    ):
        super().__init__()
        self.drifting = drifting
        self.time_embed = nn.ModuleList(
            [] if drifting else [TimestepEmbedder(dim), TimestepEmbedder(dim)]
        )
        self.cond_embed = nn.Linear(condition_dim or dim, dim)
        self.input_proj = nn.Linear(latent_dim, dim)
        self.res_blocks = nn.ModuleList(AdaLNResBlock(dim) for _ in range(depth))
        self.final_layer = FinalLayer(dim, latent_dim)

    def lsd_time_condition(self) -> torch.Tensor:
        """Return the [1, dim] condition for Lagrangian self-distillation from 0 to 1."""
        s, t = torch.zeros(1, 1), torch.ones(1, 1)
        return (self.time_embed[0](s) + self.time_embed[1](t)) / 2

    def forward(
        self, c: torch.Tensor, x: torch.Tensor, t_cond: torch.Tensor | None
    ) -> torch.Tensor:
        x = self.input_proj(x)
        y = self.cond_embed(c)
        if not self.drifting:
            if t_cond is None:
                raise ValueError("LSD flow requires a time condition")
            y = t_cond + y
        for block in self.res_blocks:
            x = block(x, y)
        return self.final_layer(x, y)
