# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Tuple

import torch
from torch import nn

from .config import MimiConfig
from .transformer import Transformer


class StreamingConv1d(nn.Module):
    """Pass the last kernel_size - 1 input frames as prev to stream across calls.
    Pass None for a stateless convolution.
    """

    def __init__(self, cin: int, cout: int, kernel_size: int):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel_size)

    @property
    def state_len(self) -> int:
        return self.conv.kernel_size[0] - 1

    def forward(
        self, x: torch.Tensor, prev: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if prev is None:
            return self.conv(x), None
        xx = torch.cat([prev, x], 2)
        return self.conv(xx), xx[:, :, xx.shape[2] - prev.shape[2] :]


class StreamingConvTranspose1d(nn.Module):
    """Pass the bias-free overlap of kernel_size - stride samples to the next call."""

    def __init__(
        self,
        cin: int,
        cout: int,
        kernel_size: int,
        stride: int,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.convtr = nn.ConvTranspose1d(
            cin, cout, kernel_size, stride=stride, groups=groups, bias=bias
        )

    @property
    def state_len(self) -> int:
        return self.convtr.kernel_size[0] - self.convtr.stride[0]

    def forward(
        self, x: torch.Tensor, partial: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.convtr(x)
        pt, n = partial.shape[2], y.shape[2]
        out = torch.cat([y[:, :, :pt] + partial, y[:, :, pt : n - pt]], 2)
        tail = y[:, :, n - pt :]
        bias = self.convtr.bias
        if bias is not None:
            tail = tail - bias.view(1, -1, 1)
        return out, tail


class SEANetResBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int, compress: int):
        super().__init__()
        hidden = dim // compress
        self.block = nn.ModuleList(
            [
                nn.ELU(),
                StreamingConv1d(dim, hidden, kernel_size),
                nn.ELU(),
                StreamingConv1d(hidden, dim, 1),
            ]
        )

    def forward(self, x: torch.Tensor, prev: torch.Tensor):
        h, prev = self.block[1](self.block[0](x), prev)
        h, _ = self.block[3](self.block[2](h), None)
        return x + h, prev


class SEANetDecoder(nn.Module):
    def __init__(self, cfg: MimiConfig):
        super().__init__()
        mult = 2 ** len(cfg.ratios)
        layers: List[nn.Module] = [
            StreamingConv1d(cfg.mimi_hidden_dim, mult * cfg.n_filters, cfg.kernel_size)
        ]
        for ratio in cfg.ratios:
            cin = mult * cfg.n_filters
            layers += [
                nn.ELU(),
                StreamingConvTranspose1d(cin, cin // 2, 2 * ratio, ratio),
                SEANetResBlock(cin // 2, cfg.residual_kernel_size, cfg.compress),
            ]
            mult //= 2
        layers += [nn.ELU(), StreamingConv1d(cfg.n_filters, 1, cfg.last_kernel_size)]
        self.model = nn.ModuleList(layers)


class MimiTransformer(nn.Module):
    def __init__(self, cfg: MimiConfig):
        super().__init__()
        self.input_proj = (
            nn.Linear(cfg.mimi_dim, cfg.mimi_hidden_dim, bias=False)
            if cfg.mimi_dim != cfg.mimi_hidden_dim
            else nn.Identity()
        )
        self.transformer = Transformer(
            cfg.mimi_layers, cfg.mimi_hidden_dim, cfg.mimi_ffn_dim, True
        )


class Upsample(nn.Module):
    """Upsample codec frames to the transformer rate."""

    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.convtr = StreamingConvTranspose1d(
            dim, dim, 2 * stride, stride, groups=dim, bias=False
        )

    def forward(self, x: torch.Tensor, partial: torch.Tensor):
        return self.convtr(x, partial)


class Quantizer(nn.Module):
    def __init__(self, cfg: MimiConfig):
        super().__init__()
        self.output_proj = nn.Conv1d(cfg.latent_dim, cfg.mimi_dim, 1, bias=False)


class MimiDecoder(nn.Module):
    def __init__(self, cfg: MimiConfig):
        super().__init__()
        self.cfg = cfg
        self.rope_layout = "interleaved"
        s = cfg.upsample_stride
        self.quantizer = Quantizer(cfg)
        self.upsample = Upsample(cfg.mimi_dim, s)
        self.decoder_transformer = MimiTransformer(cfg)
        self.decoder = SEANetDecoder(cfg)

    def to_half_split_rope(self) -> None:
        if self.rope_layout == "interleaved":
            self.decoder_transformer.transformer.to_half_split_rope(self.cfg.mimi_heads)
            self.rope_layout = "half_split"
