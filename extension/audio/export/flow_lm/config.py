# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class FlowLMConfig:
    dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    ffn_dim: int = 2048
    max_period: float = 10000.0
    text_bins: int = 4000
    latent_dim: int = 32
    flow_depth: int = 6
    eos_threshold: float = 4.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads


@dataclass(frozen=True)
class MimiConfig:
    context_includes_current: ClassVar[bool] = False
    latent_dim: int = 32
    sample_rate: int = 24000
    frame_rate: float = 12.5
    mimi_dim: int = 512
    mimi_transformer_dim: int | None = None
    n_filters: int = 64
    ratios: tuple[int, ...] = (6, 5, 4)
    kernel_size: int = 7
    last_kernel_size: int = 3
    residual_kernel_size: int = 3
    compress: int = 2
    mimi_heads: int = 8
    mimi_layers: int = 2
    mimi_ffn_dim: int = 2048
    mimi_context: int = 250
    mimi_max_period: float = 10000.0

    @property
    def mimi_hidden_dim(self) -> int:
        return self.mimi_transformer_dim or self.mimi_dim

    @property
    def mimi_head_dim(self) -> int:
        return self.mimi_hidden_dim // self.mimi_heads

    @property
    def hop_length(self) -> int:
        return math.prod(self.ratios)

    @property
    def upsample_stride(self) -> int:
        stride = self.sample_rate / self.hop_length / self.frame_rate
        if stride != int(stride):
            raise ValueError("sample_rate / prod(ratios) / frame_rate must be whole")
        return int(stride)

    @property
    def frame_samples(self) -> int:
        return self.hop_length * self.upsample_stride
