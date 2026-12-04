# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Modules for the LFM-style decoder-layer custom ops (gated short conv,
rms_norm_add, sigmoid_gate, swa_mask) in the WebGPU op tests."""

import torch
from executorch.backends.webgpu.test.ops import lfm3_ops

lfm3_ops.register_webgpu_features()


class ShortConvModule(torch.nn.Module):
    """variant: "conv", "conv2" (with keep), "state", "state2" (keep) or
    "state3" (step flags)."""

    def __init__(self, variant: str, channels: int = 64, kernel: int = 3) -> None:
        super().__init__()
        self.variant = variant
        g = torch.Generator().manual_seed(0)
        self.weight = torch.nn.Parameter(torch.randn(channels, 1, kernel, generator=g))

    def forward(self, bcx, state, *flags):
        ops = torch.ops.lfm3
        if self.variant == "conv":
            return ops.short_conv(bcx, state, self.weight)
        if self.variant == "conv2":
            return ops.short_conv2(bcx, state, flags[0], self.weight)
        if self.variant == "state":
            return ops.short_conv_state(bcx, state)
        if self.variant == "state2":
            return ops.short_conv_state2(bcx, state, flags[0])
        return ops.short_conv_state3(bcx, state, flags[0])


class RmsNormAddModule(torch.nn.Module):
    def __init__(self, width: int = 64, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, width))
        self.eps = eps

    def forward(self, x, residual):
        return torch.ops.lfm3.rms_norm_add(x, residual, self.weight, self.eps)


class SigmoidGateModule(torch.nn.Module):
    def forward(self, x, g):
        return torch.ops.lfm3.sigmoid_gate(x, g)


class SwaMaskModule(torch.nn.Module):
    def __init__(self, window: int, max_len: int) -> None:
        super().__init__()
        self.window = window
        self.max_len = max_len

    def forward(self, cache_position):
        return torch.ops.lfm3.swa_mask(cache_position, self.window, self.max_len)
