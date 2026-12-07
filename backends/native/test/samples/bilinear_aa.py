# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Antialiased bilinear resize cases for eager and float64 sample references."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class Resize(torch.nn.Module):
    def __init__(self, size: tuple[int, int]) -> None:
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x, size=self.size, mode="bilinear", align_corners=False, antialias=True
        )


def _boundary_inputs() -> list[tuple[torch.Tensor]]:
    ramp = torch.arange(7 * 9, dtype=torch.float32).reshape(1, 1, 7, 9)
    corners = torch.zeros_like(ramp)
    corners[0, 0, 0, 0] = 255.0
    corners[0, 0, -1, -1] = -255.0
    checker = (ramp.remainder(2) * 2 - 1) * 255.0
    return [(ramp,), (corners,), (checker,)]


def _extreme_inputs() -> list[tuple[torch.Tensor]]:
    limit = torch.finfo(torch.float32).max / 8
    x = torch.tensor([limit, -limit, 1e-30, -1e-30, 0.0, -0.0])
    return [(x.repeat(8).reshape(1, 2, 4, 6),)]


def _nonfinite_inputs(
    positions: tuple[tuple[int, int], ...] = ((0, 0), (3, 4)),
) -> list[tuple[torch.Tensor]]:
    inputs = []
    for value in (float("nan"), float("inf"), -float("inf")):
        for row, col in positions:
            x = torch.arange(7 * 9, dtype=torch.float32).reshape(1, 1, 7, 9)
            x[0, 0, row, col] = value
            inputs.append((x,))
    return inputs


def _cached_replay() -> Case:
    case = chain(
        "dynamic_images",
        Resize((7, 9)),
        (1, 3, Dim("height", min=5, max=15), Dim("width", min=7, max=23)),
    )
    generator = torch.Generator().manual_seed(193)
    case.inputs.insert(
        1, (torch.randn(case.inputs[0][0].shape, generator=generator),)
    )
    case.inputs.insert(
        4, (torch.randn(case.inputs[3][0].shape, generator=generator),)
    )
    return case


def cases() -> list[Case]:
    return [
        Case("position_grid_16_14", Resize((14, 14)), draws(3, (1, 32, 16, 16))),
        Case("position_grid_rectangle", Resize((14, 20)), draws(3, (1, 8, 16, 16))),
        Case("upsample", Resize((8, 11)), draws(3, (2, 3, 3, 5))),
        Case("downsample", Resize((3, 4)), draws(3, (2, 2, 9, 13))),
        Case("wide", Resize((7, 9)), draws(2, (1, 3, 3, 41))),
        Case("tall", Resize((9, 5)), draws(2, (1, 3, 43, 2))),
        Case("height_only", Resize((11, 7)), draws(2, (1, 2, 5, 7))),
        Case("width_only", Resize((5, 3)), draws(2, (1, 2, 5, 7))),
        Case("identity", Resize((7, 9)), _boundary_inputs() + _nonfinite_inputs()),
        Case("singleton_height", Resize((5, 3)), draws(2, (1, 3, 1, 7))),
        Case("singleton_width", Resize((3, 5)), draws(2, (1, 3, 7, 1))),
        Case("singleton_pixel", Resize((7, 9)), draws(2, (1, 3, 1, 1))),
        Case("to_one_pixel", Resize((1, 1)), draws(2, (1, 3, 7, 9))),
        Case("boundary_up", Resize((13, 17)), _boundary_inputs()),
        Case("boundary_down", Resize((3, 4)), _boundary_inputs()),
        Case("extreme_up", Resize((7, 11)), _extreme_inputs()),
        Case("extreme_down", Resize((2, 3)), _extreme_inputs()),
        Case("nonfinite_up", Resize((13, 17)), _nonfinite_inputs()),
        Case("nonfinite_down", Resize((3, 4)), _nonfinite_inputs()),
        Case(
            "nonfinite_zero_taps", Resize((7, 17)), _nonfinite_inputs(((3, 5),))
        ),
        _cached_replay(),
    ]
