# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Index of the first maximum, with NaN ranked above every value."""

import torch
from executorch.backends.native.test.samples.cases import Case, chain, draws
from torch.export import Dim


class _Argmax(torch.nn.Module):
    def __init__(
        self, dim: int | None, keepdim: bool = False, *, transpose: bool = False
    ) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.transpose = transpose

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.transpose:
            x = x.transpose(0, 1)
        return torch.ops.aten.argmax.default(x, self.dim, self.keepdim)


def cases() -> list[Case]:
    nan, inf = torch.nan, torch.inf
    special = torch.tensor(
        [
            [1.0, 3.0, 3.0, -2.0, 3.0, 0.0],
            [-inf, -inf, -inf, -inf, -inf, -inf],
            [inf, 2.0, inf, 1.0, 0.0, -1.0],
            [0.5, nan, inf, nan, 9.0, 1.0],
            [inf, 4.0, 2.0, 3.0, 1.0, nan],
            [-0.0, 0.0, -0.0, 0.0, -1.0, -2.0],
            [-1.0, -0.0, 0.0, -0.0, -3.0, -0.5],
            [nan, nan, nan, nan, nan, nan],
        ],
        dtype=torch.float32,
    )
    return [
        Case("vocab_rows", _Argmax(-1), draws(3, (2, 6, 1025))),
        Case("middle_keepdim", _Argmax(1, keepdim=True), draws(2, (3, 7, 5))),
        Case("first_dim", _Argmax(0), draws(2, (6, 4))),
        Case("all_dims", _Argmax(None), draws(2, (4, 9))),
        Case("all_dims_keepdim", _Argmax(None, keepdim=True), draws(2, (3, 5))),
        Case("strided", _Argmax(-1, transpose=True), draws(2, (33, 4))),
        Case("special_values", _Argmax(-1), [(special,)]),
        Case("special_values_dim0", _Argmax(0), [(special,)]),
        Case("scalar", _Argmax(None), draws(2, ())),
        Case("scalar_dim", _Argmax(0, keepdim=True), [(torch.tensor(nan),)]),
        chain("dynamic_frames", _Argmax(-1), (Dim("frames", min=2, max=40), 129)),
        chain("dynamic_vocab", _Argmax(-1), (3, Dim("vocab", min=2, max=300))),
    ]
