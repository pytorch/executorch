# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Base-10 logarithm on positive magnitudes and IEEE special values."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _Log10(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.log10.default(x)


def _positive(
    shape: tuple[int, ...] | list[int], *, generator: torch.Generator
) -> torch.Tensor:
    exponents = torch.empty(shape, dtype=torch.float32).uniform_(
        -30, 30, generator=generator
    )
    return torch.pow(10.0, exponents)


def cases() -> list[Case]:
    special = torch.tensor(
        [[0.0, -0.0, -1.0, -torch.inf], [torch.nan, torch.inf, 1.0, 10.0]],
        dtype=torch.float32,
    )
    return [
        Case("positive_spread", _Log10(), draws(4, (4, 128), sampler=_positive)),
        chain(
            "dynamic_mel",
            _Log10(),
            (2, 80, Dim("frames", min=5, max=67)),
            sampler=_positive,
        ),
        Case("special_values", _Log10(), [(special,)]),
    ]
