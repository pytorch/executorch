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
- ``cache_attention_compressed(q, k, k_params, v, v_params, start, window,
  scale, storage)``: the same over a layer kept compressed (``kv_quant_impl =
  auto``), its K and V as codes ``[1, G, slots, D / 2]`` uint8 and parameters
  ``[1, G, slots, D / 16]`` float16 of format ``storage`` (an ExecuTorch
  ``KVStorage``: 1 Q4_GS32_ZPF16, 2 Q4_1), as ``MLXKVCodec.h``'s
  ``compress_kv_storage`` writes them.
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

lib.define(
    "cache_attention_compressed(Tensor q, Tensor k, Tensor k_params, Tensor v, "
    "Tensor v_params, SymInt start, SymInt window, float scale, int storage) "
    "-> Tensor"
)

#: ExecuTorch's KVStorage values of the compressed formats.
Q4_GS32_ZPF16, Q4_1 = 1, 2


def decompress(codes, params, storage: int):
    """The values compressed rows hold, in float32: Q4_GS32_ZPF16's (code +
    zero point) * scale rounded to BF16, or Q4_1's code * d + minimum."""
    q = torch.stack((codes & 15, codes >> 4), -1).flatten(-2).float()
    *lead, d = q.shape
    g = q.view(*lead, d // 32, 32)
    p = params.float().view(*lead, d // 32, 2)
    p0, p1 = p[..., :1], p[..., 1:]
    if storage == Q4_GS32_ZPF16:
        y = ((g + p1) * p0).bfloat16().float()
    elif storage == Q4_1:
        y = g * p0 + p1
    else:
        raise ValueError(f"no compressed KV storage {storage}")
    return y.view(*lead, d)


def cache_attention_compressed(
    q, k, k_params, v, v_params, start: int, window: int, scale: float, storage: int
):
    return cache_attention(
        q,
        decompress(k, k_params, storage).to(q.dtype),
        decompress(v, v_params, storage).to(q.dtype),
        start,
        window,
        scale,
    )


lib.impl(
    "cache_attention_compressed",
    cache_attention_compressed,
    "CompositeImplicitAutograd",
)

CACHE_ATTENTION = torch.ops.mlx_helion.cache_attention.default
CACHE_ATTENTION_COMPRESSED = torch.ops.mlx_helion.cache_attention_compressed.default
