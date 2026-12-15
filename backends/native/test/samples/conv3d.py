# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kernel-sized image patch Conv3d and the logical views used to patchify images."""

import math

import torch
import torch.nn.functional as F
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class PatchConv(torch.nn.Module):
    def __init__(
        self,
        kernel: tuple[int, int, int] = (2, 14, 14),
        channels: int = 3,
        out_channels: int = 32,
        strided: bool = False,
        half_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.kernel = kernel
        self.strided = strided
        self.half_checkpoint = half_checkpoint
        generator = torch.Generator().manual_seed(17)
        weight = torch.randn(out_channels, channels, *kernel, generator=generator)
        weight /= math.sqrt(channels * math.prod(kernel))
        if half_checkpoint:
            weight = weight.half().float()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.strided:
            x = x.permute(0, 4, 1, 2, 3)
        weight = self.weight
        if self.half_checkpoint:
            weight = weight.half().to(x.dtype)
        return F.conv3d(x, weight, stride=self.kernel)


class Patchify(torch.nn.Module):
    def __init__(self, patch: int = 14, merge: int = 2, temporal: int = 2) -> None:
        super().__init__()
        self.patch, self.merge, self.temporal = patch, merge, temporal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        grid_h, grid_w = height // self.patch, width // self.patch
        patches = x[:, None].expand(-1, self.temporal, -1, -1, -1)
        patches = patches.reshape(
            batch,
            1,
            self.temporal,
            channels,
            grid_h // self.merge,
            self.merge,
            self.patch,
            grid_w // self.merge,
            self.merge * self.patch,
        )
        patches = patches.reshape(
            batch,
            self.temporal,
            channels,
            grid_h // self.merge,
            self.merge,
            self.patch,
            grid_w // self.merge,
            self.merge,
            self.patch,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return patches.reshape(-1, channels * self.temporal * self.patch**2)


class Permute(torch.nn.Module):
    def __init__(self, dims: tuple[int, ...]) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(self.dims)


class Expand(torch.nn.Module):
    def __init__(self, sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.sizes = sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.expand(self.sizes)


def _repeat_first_shape(case: Case) -> Case:
    generator = torch.Generator().manual_seed(193)
    case.inputs.insert(
        1, tuple(torch.randn(x.shape, generator=generator) for x in case.inputs[0])
    )
    return case


def cases() -> list[Case]:
    patches = Dim("patches", min=1, max=17)
    return [
        Case("qwen_patch", PatchConv(), draws(3, (7, 3, 2, 14, 14))),
        Case("single_patch", PatchConv(), draws(3, (1, 3, 2, 14, 14))),
        Case("unit_kernel", PatchConv((1, 1, 1), 1, 1), draws(3, (3, 1, 1, 1, 1))),
        Case("rectangular", PatchConv((2, 3, 5), 2, 7), draws(3, (4, 2, 2, 3, 5))),
        Case("strided_patch", PatchConv(strided=True), draws(3, (5, 2, 14, 14, 3))),
        Case(
            "half_checkpoint",
            PatchConv(half_checkpoint=True),
            draws(3, (5, 3, 2, 14, 14)),
        ),
        _repeat_first_shape(
            chain("dynamic_patches", PatchConv(), (patches, 3, 2, 14, 14))
        ),
    ]


def shape_cases() -> list[Case]:
    result = [
        Case("patchify_image", Patchify(), draws(3, (2, 3, 56, 84))),
        Case(
            "expand_many_axes",
            Expand((2, 3, 2, 4, 2, 3, 2, 3, 2)),
            draws(3, (1, 3, 1, 4, 1, 3, 1, 3, 1)),
        ),
        Case(
            "expand_added_axes",
            Expand((2, 3, 2, 3, 2, 3, 2, 3)),
            draws(3, (1, 3, 1, 3)),
        ),
        Case("move_folded_one", Permute((1, 0, 2, 3, 4)), draws(3, (1, 2, 3, 4, 5))),
    ]
    for rank in range(5, 10):
        dims = tuple(reversed(range(rank)))
        result.append(Case(f"reverse_rank{rank}", Permute(dims), draws(3, (2,) * rank)))
    return result
