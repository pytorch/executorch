# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The MLX backend's Helion ops: interface schemas, never in a graph.

Each states a computation Helion variants are pinned for, as the call they
are matched against; its plain-PyTorch decomposition defines what a variant's
launches compute, and is the eager reference their numerics are checked with.

- ``cache_attention(q, k, v, start, window, scale)``: attention over a layer
  of the off-graph KV cache after its write is staged (``MLXCacheStaging``): k
  and v the layer's physical buffers ``[1, G, slots, D]``, position ``p`` in
  slot ``p % slots`` for a sliding window of ``window`` keys, in slot ``p``
  for full attention (``window`` 0).
"""

import torch
import torch.nn.functional as F

lib = torch.library.Library("mlx_helion", "DEF")
lib.define(
    "cache_attention(Tensor q, Tensor k, Tensor v, SymInt start, SymInt window, "
    "float scale) -> Tensor"
)


def cache_attention(q, k, v, start: int, window: int, scale: float):
    t, n = q.shape[2], k.shape[2]
    end = start + t
    begin = max(0, start - window + 1) if window else 0
    pos = torch.arange(begin, end, device=q.device)
    slots = pos % n if window else pos
    qpos = torch.arange(start, end, device=q.device)
    mask = pos[None, :] <= qpos[:, None]
    if window:
        mask &= pos[None, :] > qpos[:, None] - window
    return F.scaled_dot_product_attention(
        q, k[:, :, slots], v[:, :, slots], attn_mask=mask, scale=scale, enable_gqa=True
    )


lib.impl("cache_attention", cache_attention, "CompositeImplicitAutograd")

CACHE_ATTENTION = torch.ops.mlx_helion.cache_attention.default
