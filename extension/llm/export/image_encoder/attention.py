# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention within packed segments that the host bounds with a mask."""

import torch
import torch.nn as nn
from transformers import AttentionInterface, PretrainedConfig

# Transformers takes its packed vision attention branch, which hands the whole
# sequence to the attention function, only for an implementation whose name
# contains "flash"; its other branch splits the sequence at cu_seqlens, which
# an image encoder passes as None.
SEGMENT_ATTENTION = "flash_segment_mask"


def segment_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    segment_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Attention of each row within its segment, given as an additive mask, or
    over all rows without one."""
    if dropout:
        raise ValueError("segment attention does not support dropout")
    if attention_mask is not None:
        raise ValueError("segment attention takes segment_mask")
    if kwargs.get("cu_seq_lens_q") is not None:
        # Transformers' own vision forward passes its segments this way; an
        # image encoder passes them as segment_mask.
        raise ValueError("segment attention takes segment_mask, not cu_seq_lens_q")
    output = nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None if segment_mask is None else segment_mask.to(query.dtype),
        scale=scaling,
    )
    return output.transpose(1, 2).contiguous(), None


def use_segment_attention(config: PretrainedConfig) -> None:
    AttentionInterface.register(SEGMENT_ATTENTION, segment_attention_forward)
    config._attn_implementation = SEGMENT_ATTENTION
