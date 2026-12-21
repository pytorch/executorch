# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion Metal attention over the MLX cache's compressed 4-bit K/V.

A full-attention layer kept compressed (``kv_quant_impl = auto``) holds, per
K and V, its codes ``[1, G, slots, D / 2]`` uint8 (value 2j of a row in the
low nibble of byte j) and their parameters ``[1, G, slots, D / 16]`` float16,
each group of 32 values' two in head-dim order (``MLXKVCodec.h``'s
``compress_kv_storage``): Q4_GS32_ZPF16's scale and zero point, value
``(code + zero point) * scale``, or Q4_1's d and minimum, ``code * d +
minimum``. ``q4kv_partial`` reads Q4_GS32_ZPF16's codes as int32 words
``[G, slots, D / 8]`` (value 8w + j nibble j of word w) and decodes each K
and V tile in registers to the values the format holds, ``(code + zero point)
* scale`` in float32 rounded to BF16 (``MLXKVCodec.h``'s ``dequantize``), the
BF16 operands of its matrix products. ``gqa_attention_combine``
(``m5_max_attention_kernels``) merges its chunks.
"""

from __future__ import annotations

import helion.language as hl
import torch

F32 = torch.float32
BF16 = torch.bfloat16
LOG2E = 1.44269504


def _decoded(words, params, gi, tile_n, transposed: bool):
    """A tile's BF16 values from its words ``[n, D / 8]`` of a codes plane,
    each word's 8 nibbles as parts merged into the head dim (128), with its
    group's scale and zero point (group w // 4): ``[n, D]``, or ``[D, n]``
    with ``transposed`` (QK's K operand, head dim first)."""
    wi = hl.arange(16)
    scale = params[gi, tile_n, (wi // 4) * 2].to(F32)
    zero = params[gi, tile_n, (wi // 4) * 2 + 1].to(F32)
    if transposed:
        words, scale, zero = words.T, scale.T, zero.T
    parts = []
    for j in range(8):
        c = ((words >> (4 * j)) & 15).to(F32)
        parts.append(((c + zero) * scale).to(BF16))
    if transposed:
        return torch.stack(parts, dim=1).reshape([128, words.size(1)])
    return torch.stack(parts, dim=2).reshape([words.size(0), 128])


def q4kv_partial(
    q: torch.Tensor,
    kc: torch.Tensor,
    kp: torch.Tensor,
    vc: torch.Tensor,
    vp: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a compressed full-attention layer, where
    slot ``s`` holds position ``s``: q ``[G, R, D]`` (row r = j * T + t of
    head g * R / T + j), kc / vc ``[G, slots, D / 8]`` int32, kp / vp ``[G,
    slots, D / 16]`` float16 (each group's scale and zero point), pos ``[T]``
    the queries' positions. The chunks
    split ``[0, pos[0] + T)``; each writes its normalized output ``o``
    ``[chunks, G, R, D]`` and log2-sum-exp ``lse`` ``[chunks, G, R]`` in
    float32. QK and P.V are BF16 matrix products with float32 accumulation;
    the online softmax runs in float32."""
    g, r, d = q.size()
    t = pos.size(0)
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(kc.size(0))
    hl.specialize(kc.size(2))
    hl.specialize(kp.size(0))
    hl.specialize(kp.size(2))
    hl.specialize(vc.size(0))
    hl.specialize(vc.size(2))
    hl.specialize(vp.size(0))
    hl.specialize(vp.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(kc.stride(1))
    hl.specialize(kc.stride(2))
    hl.specialize(kp.stride(1))
    hl.specialize(kp.stride(2))
    hl.specialize(vc.stride(1))
    hl.specialize(vc.stride(2))
    hl.specialize(vp.stride(1))
    hl.specialize(vp.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, 1, None]):
        gi = tile_g.begin
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t
        m_i = hl.full([tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_r], dtype=F32)
        acc = hl.zeros([tile_r, d], dtype=F32)
        qt = q[gi, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kdt = _decoded(kc[gi, tile_n, :], kp, gi, tile_n, True)
            qk = hl.dot(qt, kdt, out_dtype=F32)
            qk = torch.where(
                tile_n.index[None, :] <= last[:, None], qk * qk_scale, float("-inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            vd = _decoded(vc[gi, tile_n, :], vp, gi, tile_n, False)
            acc = torch.addmm(acc * alpha[:, None], p.to(BF16), vd)
            m_i = m_ij
        o[tile_c.begin, gi, tile_r, :] = acc / torch.where(l_i > 0, l_i, 1.0)[:, None]
        lse[tile_c.begin, gi, tile_r] = m_i + torch.log2(l_i)
    return o, lse
