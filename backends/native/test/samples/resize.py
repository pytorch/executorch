# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Antialiased F32 bicubic resize cases with eager and float64 references."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _Resize(torch.nn.Module):
    def __init__(self, size: tuple[int, int], strided: bool = False) -> None:
        super().__init__()
        self.size = size
        self.strided = strided

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.strided:
            x = x.transpose(-2, -1)
        return F.interpolate(
            x, size=self.size, mode="bicubic", align_corners=False, antialias=True
        )


def _rgb(shape: tuple[int, ...], *, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(shape, generator=generator) * 255.0


def _boundary_inputs() -> list[tuple[torch.Tensor]]:
    ramp = torch.arange(7 * 9, dtype=torch.float32).reshape(1, 1, 7, 9)
    corners = torch.zeros_like(ramp)
    corners[0, 0, 0, 0] = 255.0
    corners[0, 0, -1, -1] = -255.0
    checker = (ramp.remainder(2) * 2 - 1) * 255.0
    return [(ramp,), (corners,), (checker,)]


def _nonfinite_inputs() -> list[tuple[torch.Tensor]]:
    inputs = []
    for value in (float("nan"), float("inf"), -float("inf")):
        x = torch.arange(7 * 9, dtype=torch.float32).reshape(1, 1, 7, 9)
        x[0, 0, 0, 0] = value
        inputs.append((x,))
        y = x.clone()
        y[0, 0, 0, 0] = 0.0
        y[0, 0, 3, 4] = value
        inputs.append((y,))
    return inputs


def _cached_replay() -> Case:
    case = chain(
        "dynamic_images",
        _Resize((7, 9)),
        (1, 3, Dim("height", min=5, max=15), Dim("width", min=7, max=23)),
        sampler=_rgb,
    )
    generator = torch.Generator().manual_seed(193)
    case.inputs.insert(1, (_rgb(tuple(case.inputs[0][0].shape), generator=generator),))
    return case


def resize_cases() -> list[Case]:
    return [
        Case(
            "image_480_640",
            _Resize((196, 252)),
            draws(2, (1, 3, 480, 640), sampler=_rgb),
        ),
        Case(
            "image_pipeline_480_640",
            _Resize((168, 252)),
            draws(2, (1, 3, 480, 640), sampler=_rgb),
        ),
        Case("upsample", _Resize((8, 11)), draws(3, (2, 3, 3, 5))),
        Case("downsample", _Resize((3, 4)), draws(3, (2, 2, 9, 13))),
        Case("wide", _Resize((7, 9)), draws(2, (1, 3, 3, 41))),
        Case("tall", _Resize((9, 5)), draws(2, (1, 3, 43, 2))),
        Case("height_only", _Resize((11, 7)), draws(2, (1, 2, 5, 7))),
        Case("width_only", _Resize((5, 3)), draws(2, (1, 2, 5, 7))),
        Case("identity", _Resize((7, 9)), _boundary_inputs() + _nonfinite_inputs()),
        Case("singleton_height", _Resize((5, 3)), draws(2, (1, 3, 1, 7))),
        Case("singleton_width", _Resize((3, 5)), draws(2, (1, 3, 7, 1))),
        Case("singleton_pixel", _Resize((7, 9)), draws(2, (1, 3, 1, 1))),
        Case("to_one_pixel", _Resize((1, 1)), draws(2, (1, 3, 7, 9))),
        Case("boundary_up", _Resize((13, 17)), _boundary_inputs()),
        Case("boundary_down", _Resize((3, 4)), _boundary_inputs()),
        Case("nonfinite_up", _Resize((13, 17)), _nonfinite_inputs()),
        Case("nonfinite_down", _Resize((3, 4)), _nonfinite_inputs()),
        Case("nonfinite_zero_taps", _Resize((7, 27)), _nonfinite_inputs()),
        Case("strided", _Resize((5, 7), strided=True), draws(3, (1, 3, 16, 22))),
        _cached_replay(),
    ]
