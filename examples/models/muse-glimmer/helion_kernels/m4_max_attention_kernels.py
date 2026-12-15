# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion Metal attention kernels for Muse Glimmer's BF16 off-graph cache on M4 Max.

GQA-packed flash-decoding attention over the cache's staged K/V: a partial per
key chunk writing a normalized partial output and its base-2 log-sum-exp, and
a combine merging the chunks. q is [G, HPG * T, D]: row r of KV head g is
query head g * HPG + r // T at position pos[0] + r % T; k and v are [G, slots,
D], slot s holding position s. QK and P.V are BF16 matrix products (P rounded
to BF16) with FP32 accumulation, and the online softmax runs in FP32. Each
kernel specializes every size and inner stride but the buffer's slots:
captured shape-generically, Helion treats an unspecialized stride as known
only at run time and copies every MPP operand through threadgroup memory; with
these specialized, MPP reads the K and V tiles from device memory, and one
compiled kernel serves every buffer size.
"""

from __future__ import annotations

import helion.language as hl
import torch

F32 = torch.float32


def gqa_causal_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """gqa_attention_partial for the causal (global) layers, over the whole
    cache: k, v [G, capacity, D] hold pos[0] + T live keys (pos [T] are the
    block's positions), and query row r (position t = r % T) sees keys 0 ..
    pos[0] + t.  No mask tensor and every shape static: the live length is
    read from pos, so one compiled kernel serves every context length.  Each
    of the fixed number of chunks covers ceil(live / chunks) keys."""
    g, r, d = q.size()
    t = pos.size(0)
    hl.specialize(d)
    hl.specialize((g, r, t))
    hl.specialize(
        (
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(1),
            k.stride(2),
            v.stride(1),
            v.stride(2),
        )
    )
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * 1.44269504  # exp2
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t  # the last key each row sees
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32) * qk_scale
            qk = torch.where(
                tile_n.index[None, None, :] <= last[None, :, None], qk, float("-inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse


def gqa_ring_window_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """gqa_ring_attention_partial for ExecuTorch's off-graph sliding-window storage, a ring that holds position p at
    slot p % n and has no mask tensor: each slot's position is the latest one at or before the block's end that maps
    to it, p(s) = s + n * floor((end - 1 - s) / n) with end = pos[0] + T, and query row r (position pos[0] + r % T)
    sees the slots whose p(s) lies in (its position - window, its position].  Until end reaches n the chunks cover
    only slots [0, end).  pos [T] are the block's positions."""
    g, r, d = q.size()
    n = k.size(1)
    t = pos.size(0)
    hl.specialize(d)
    hl.specialize((g, r, t))
    hl.specialize(
        (
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(1),
            k.stride(2),
            v.stride(1),
            v.stride(2),
        )
    )
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * 1.44269504  # exp2
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        end_pos = pos[0] + t
        live = torch.where(end_pos < n, end_pos, n)
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        qpos = pos[0] + tile_r.index % t
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32) * qk_scale
            # slots below live all hold written positions: end - 1 - s >= 0 for s < live <= end
            kpos = tile_n.index + n * ((end_pos - 1 - tile_n.index) // n)
            seen = (kpos[None, :] <= qpos[:, None]) & (
                kpos[None, :] > qpos[:, None] - window
            )
            qk = torch.where(seen[None, :, :], qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse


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
