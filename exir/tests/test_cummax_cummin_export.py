# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.exir import to_edge_transform_and_lower


class CumulativeExtremum(torch.nn.Module):
    def __init__(self, op: str) -> None:
        super().__init__()
        self.op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.op == "cummax":
            return torch.cummax(x, dim=-1).values
        return torch.cummin(x, dim=-1).values


@pytest.mark.parametrize("op", ("cummax", "cummin"))
def test_cumulative_extremum_exports_to_executorch(op: str) -> None:
    model = CumulativeExtremum(op)
    exported_program = torch.export.export(
        model,
        (torch.randn(1, 2, 6, 7),),
    )

    executorch_program = to_edge_transform_and_lower(exported_program).to_executorch()

    assert executorch_program is not None
