# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Operator replacements for audio export."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class LayerNormFromRMSNorm(nn.Module):
    """LayerNorm whose mean is a linear with weight 1/D (exact for D a power
    of two) followed by the RMS-norm pattern, which follows a resized sequence
    length without a native_layer_norm or mean.dim resize hook."""

    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        (dim,) = norm.normalized_shape
        self.weight, self.bias, self.eps = norm.weight, norm.bias, norm.eps
        self.register_buffer("mean_weight", torch.full((1, dim), 1.0 / dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x - F.linear(x, self.mean_weight)
        rms = torch.rsqrt((xc * xc).mean(-1, keepdim=True) + self.eps)
        return xc * rms * self.weight + self.bias


class ELUFromExp(nn.Module):
    """ELU(alpha=1) = relu(x) + exp(min(x, 0)) - 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x) + torch.exp(torch.clamp(x, max=0.0)) - 1.0


class SiLUFromSigmoid(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConvTranspose1dAs2d(nn.Module):
    """ConvTranspose1d as a conv_transpose2d over a height-1 image. The 4-D
    weight is stored as a parameter: Vulkan prepacks only constant weights."""

    def __init__(self, convtr: nn.ConvTranspose1d):
        super().__init__()
        self.weight = nn.Parameter(
            convtr.weight.detach().unsqueeze(2), requires_grad=False
        )
        self.bias = convtr.bias
        self.stride, self.groups = convtr.stride[0], convtr.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv_transpose2d(
            x.unsqueeze(2),
            self.weight,
            self.bias,
            stride=(1, self.stride),
            groups=self.groups,
        )
        return y.squeeze(2)


class ConvTranspose1dAsConv1d(nn.Module):
    """ConvTranspose1d with kernel_size == 2 * stride as a kernel-2 Conv1d
    with stride * out_channels outputs (one per output phase), interleaved
    into the output steps."""

    def __init__(self, convtr: nn.ConvTranspose1d):
        super().__init__()
        (self.stride,) = convtr.stride
        s = self.stride
        w = convtr.weight.detach()  # [cin, cout, 2s]
        cin, cout, _ = w.shape
        # Phase j of output step p reads input p - 1 through tap j + s and
        # input p through tap j.
        taps = torch.stack([w[..., s:], w[..., :s]], -1)  # [cin, cout, s, 2]
        self.weight = nn.Parameter(
            taps.permute(1, 2, 0, 3).reshape(cout * s, cin, 2).contiguous(),
            requires_grad=False,
        )
        self.bias = convtr.bias
        self.out_channels = cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.conv1d(x, self.weight, padding=1)  # [b, cout * s, n + 1]
        b, _, n = z.shape
        s = self.stride
        y = z.view(b, self.out_channels, s, n).transpose(2, 3)
        y = y.reshape(b, self.out_channels, n * s)
        return y if self.bias is None else y + self.bias.view(1, -1, 1)


class DepthwiseConvTranspose1dAsMul(nn.Module):
    """Depthwise ConvTranspose1d with kernel_size == 2 * stride, without bias:
    each input step scales the kernel, and the halves of neighboring steps
    overlap."""

    def __init__(self, convtr: nn.ConvTranspose1d):
        super().__init__()
        (self.stride,) = convtr.stride
        channels, _, kernel = convtr.weight.shape
        self.weight = nn.Parameter(
            convtr.weight.detach().reshape(1, channels, 1, kernel), requires_grad=False
        )
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        s = self.stride
        y = x.unsqueeze(3) * self.weight  # [b, c, n, 2s]
        head = y[..., :s].reshape(b, c, n * s)
        tail = y[..., s:].reshape(b, c, n * s)
        return F.pad(head, (0, s)) + F.pad(tail, (s, 0))


def _swap(root: nn.Module, cls: type, make) -> int:
    count = 0
    for parent in list(root.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, cls):
                setattr(parent, name, make(child))
                count += 1
    return count


def decompose_elu(programs: Sequence[nn.Module]) -> int:
    return sum(_swap(p, nn.ELU, lambda m: ELUFromExp()) for p in programs)


def decompose_silu(programs: Sequence[nn.Module]) -> int:
    return sum(_swap(p, nn.SiLU, lambda m: SiLUFromSigmoid()) for p in programs)
