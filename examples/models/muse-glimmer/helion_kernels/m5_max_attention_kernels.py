# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion Metal attention kernels for Muse Glimmer's off-graph cache on M5 Max.

``gqa_attention_combine`` merges the chunks of a flash-decoding partial, each
chunk's normalized partial output and its base-2 log-sum-exp, into the output.
Row r of KV head g is query head g * HPG + r // T.
"""

from __future__ import annotations

import helion.language as hl
import torch

F32, F16 = torch.float32, torch.float16


def gqa_attention_combine(
    o: torch.Tensor, lse: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """Merge gqa_attention_partial's chunks in one pass over them: out =
    sum_c w_c o_c / sum_c w_c, w_c = 2^(lse_c - running max); a chunk whose
    keys are all masked has lse -inf and weight 0."""
    chunks, g, r, d = o.size()
    hl.specialize(d)
    hl.specialize((chunks, g, r))
    hl.specialize(
        (
            o.stride(0),
            o.stride(1),
            o.stride(2),
            lse.stride(0),
            lse.stride(1),
            like.stride(0),
            like.stride(1),
            like.stride(2),
        )
    )
    out = torch.empty_like(like)
    for tile_g, tile_r in hl.tile([g, r]):
        m = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse[tile_c.begin, tile_g, tile_r]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, None]
                + w[:, :, None] * o[tile_c.begin, tile_g, tile_r, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_r, :] = (
            acc / torch.where(wsum > 0, wsum, 1.0)[:, :, None]
        ).to(out.dtype)
    return out
