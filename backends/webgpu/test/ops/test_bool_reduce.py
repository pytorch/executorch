# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reductions over bool tensors for the WebGPU tests: `aten.any.dim` (from
SDPA's `_safe_softmax`) and `aten.sum.dim_IntList` counting true elements
(e.g. masked tokens in ESM-2's token dropout).

Imported by `cases.py`, `test_webgpu_partitioner.py` and the dynamic-shape
export.
"""

import torch

# name -> (shape, dim, keepdim). The last dim is the SDPA / token-count case;
# a middle and a leading dim reduce with inner > 1.
ANY_CONFIGS = {
    "last_dim_keep": ((1, 3, 7, 9), -1, True),
    "last_dim_drop": ((4, 33), -1, False),
    "middle_dim_keep": ((2, 5, 6), 1, True),
    "first_dim_drop": ((5, 7), 0, False),
}

# name -> (shape, dim, keepdim, dtype)
SUM_CONFIGS = {
    "token_count": ((1, 37), [-1], False, None),
    "last_dim_keep": ((3, 4, 9), [-1], True, None),
    "middle_dim_keep": ((2, 5, 6), [1], True, None),
    "float_out": ((4, 33), [-1], False, torch.float32),
}


def bool_pattern(shape) -> torch.Tensor:
    """Deterministic bool tensor whose last-dim rows include all-false rows,
    single-true rows and dense rows, so any/sum see every case."""
    *lead, last = shape
    rows = 1
    for d in lead:
        rows *= d
    out = torch.zeros(rows, last, dtype=torch.bool)
    for r in range(rows):
        kind = r % 4
        if kind == 1:
            out[r, (r * 5) % last] = True
        elif kind == 2:
            out[r] = torch.arange(last) % 3 == r % 3
        elif kind == 3:
            out[r] = True
    return out.reshape(shape)


class AnyDimModule(torch.nn.Module):
    def __init__(self, dim: int, keepdim: bool) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.aten.any.dim(x, self.dim, self.keepdim)


class BoolSumModule(torch.nn.Module):
    def __init__(self, dim, keepdim: bool, dtype=None) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sum(x, dim=self.dim, keepdim=self.keepdim, dtype=self.dtype)


class BoolReduceFromFloatModule(torch.nn.Module):
    """(x > 0) reduced three ways, each cast back to float so the dynamic-shape
    test can compare fp32 outputs: any over the last dim (kept), the true count
    per row, and any over dim 2."""

    def forward(self, x: torch.Tensor):
        b = x > 0
        return (
            b.any(-1, keepdim=True).float(),
            b.sum(-1).float(),
            b.any(2).float(),
        )
