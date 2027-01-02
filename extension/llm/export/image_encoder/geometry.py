# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host-side geometry helpers image encoders share."""

import torch


def segment_mask(cu_seqlens: torch.Tensor, rows: int) -> torch.Tensor:
    """The additive ``[1, 1, rows, rows]`` mask of the packed segments that
    ``cu_seqlens`` bounds: sorted offsets from 0 to ``rows``, as Transformers'
    ``cu_seqlens`` helpers return them, empty segments allowed."""
    index = torch.arange(rows)
    segment = (index[:, None] >= cu_seqlens[None, 1:]).sum(-1)
    return torch.where(segment[:, None] == segment[None, :], 0.0, float("-inf"))[
        None, None
    ]
