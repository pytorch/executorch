# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`aten.constant_pad_nd.default` module (DaViT window padding) for op-tests."""

import torch


class PadModule(torch.nn.Module):
    def __init__(self, pad, value=0, to_float=False):
        super().__init__()
        self.pad = tuple(pad)
        self.value = value
        self.to_float = to_float

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.pad(x, self.pad, value=self.value)
        return out.float() if self.to_float else out


def _randn(shape) -> torch.Tensor:
    g = torch.Generator().manual_seed(sum(int(x) for x in shape))
    return torch.randn(*shape, generator=g) * 0.1


def _int32(shape) -> torch.Tensor:
    """Both signs: a negative int32 has the bits of an fp32 NaN."""
    n = torch.Size(shape).numel()
    return torch.arange(-(n // 2), n - n // 2, dtype=torch.int32).reshape(shape)
