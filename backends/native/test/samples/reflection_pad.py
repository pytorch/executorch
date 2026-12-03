# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reflection padding on waveforms, images, and volumes."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _ReflectionPad1d(torch.nn.Module):
    def __init__(self, padding: tuple[int, int], *, permute: bool = False) -> None:
        super().__init__()
        self.padding = padding
        self.permute = permute

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.permute:
            x = x.permute(0, 2, 1)
        return torch.nn.functional.pad(x, self.padding, mode="reflect")


def cases_1d() -> list[Case]:
    special = torch.tensor(
        [[torch.nan, torch.inf, -torch.inf, -0.0], [1.0, -2.0, 3.0, -4.0]],
        dtype=torch.float32,
    )
    return [
        Case("waveform", _ReflectionPad1d((200, 200)), draws(2, (1, 16000))),
        chain(
            "dynamic_batched",
            _ReflectionPad1d((200, 17)),
            (Dim("batch", min=2, max=4), 2, Dim("samples", min=201, max=1024)),
        ),
        Case("strided", _ReflectionPad1d((2, 15), permute=True), draws(3, (2, 16, 3))),
        Case("zero_padding", _ReflectionPad1d((0, 0)), draws(2, (2, 1))),
        Case("special_values", _ReflectionPad1d((3, 1)), [(special,)]),
    ]


def cases_2d() -> list[Case]:
    return [
        Case("image", torch.nn.ReflectionPad2d((0, 2, 3, 1)), draws(2, (3, 4, 5))),
        chain(
            "dynamic_batched",
            torch.nn.ReflectionPad2d((2, 1, 1, 3)),
            (2, 3, Dim("height", min=4, max=8), Dim("width", min=3, max=9)),
        ),
    ]


def cases_3d() -> list[Case]:
    return [
        Case(
            "volume",
            torch.nn.ReflectionPad3d((1, 3, 0, 0, 2, 1)),
            draws(2, (2, 3, 4, 5)),
        ),
        chain(
            "dynamic_volume",
            torch.nn.ReflectionPad3d((0, 2, 3, 1, 1, 0)),
            (1, 2, Dim("depth", min=2, max=6), 4, 5),
        ),
    ]
