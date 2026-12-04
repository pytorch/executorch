# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Matmul cases with extra leading singleton batch dimensions on the right."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _Filterbank(torch.nn.Module):
    """A constant [M, K] matrix applied to [1, K, F] frames, as a mel
    filterbank is to a power spectrum."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.register_buffer("filters", torch.rand(16, 33, generator=generator))

    def forward(self, frames):
        return self.filters @ frames


class _Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


def cases() -> list[Case]:
    return [
        Case("filterbank_singleton_batch", _Filterbank(), draws(2, (1, 33, 12))),
        chain(
            "dynamic_filterbank_frames",
            _Filterbank(),
            (1, 33, Dim("frames", min=2, max=40)),
        ),
        Case(
            "matmul_leading_singletons",
            _Matmul(),
            draws(2, (2, 3, 5), (1, 1, 5, 4)),
        ),
    ]
