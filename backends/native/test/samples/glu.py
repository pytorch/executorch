# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated linear units: one half of a dimension gated by the other's sigmoid."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _Glu(torch.nn.Module):
    def __init__(self, dim: int, *, transpose: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.transpose = transpose

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.transpose:
            x = x.transpose(1, 2)
        return torch.ops.aten.glu.default(x, self.dim)


def cases() -> list[Case]:
    # Values in the first four columns, gates in the last four.
    special = torch.tensor(
        [
            [1.0, -2.0, torch.inf, torch.nan, 0.0, -100.0, 100.0, torch.inf],
            [torch.inf, -torch.inf, 3.0, -0.0, -torch.inf, -torch.inf, torch.nan, -0.0],
        ],
        dtype=torch.float32,
    )
    return [
        Case("conformer_channels", _Glu(1), draws(3, (2, 128, 37))),
        Case("last_dim", _Glu(-1), draws(3, (4, 256))),
        Case("first_dim", _Glu(0), draws(2, (6, 5, 3))),
        Case("strided", _Glu(1, transpose=True), draws(2, (2, 17, 32))),
        chain("dynamic_frames", _Glu(1), (1, 64, Dim("frames", min=3, max=65))),
        Case("special_values", _Glu(-1), [(special,)]),
    ]
