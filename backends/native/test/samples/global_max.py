# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Scalar max over all dimensions, including nonfinite inputs."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _GlobalMax(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.max.default(x)


def cases() -> list[Case]:
    special = [
        [[-torch.inf, -9, -2], [-3, -8, -4]],
        [[-torch.inf, -9, -2], [-3, torch.inf, -4]],
        [[torch.nan, 2, -1], [-torch.inf, torch.inf, 3]],
        [[1, -2, -3], [-torch.inf, 5, torch.nan]],
    ]
    return [
        Case("all_dims", _GlobalMax(), draws(4, (2, 80, 64))),
        chain("dynamic_mel", _GlobalMax(), (2, 80, Dim("frames", min=5, max=67))),
        Case("silence", _GlobalMax(), [(torch.zeros(3, 7, dtype=torch.float32),)]),
        Case("scalar", _GlobalMax(), draws(4, ())),
        Case(
            "special_values",
            _GlobalMax(),
            [
                (torch.full((2, 3), -torch.inf, dtype=torch.float32),),
                *((torch.tensor(values, dtype=torch.float32),) for values in special),
            ],
        ),
    ]
