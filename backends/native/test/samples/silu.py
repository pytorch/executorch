# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from executorch.backends.native.test.samples.cases import Case, draws


class _Silu(torch.nn.Module):
    def forward(self, x):
        return F.silu(x)


def cases() -> list[Case]:
    return [
        Case("activation", _Silu(), draws(3, (3, 7))),
    ]
