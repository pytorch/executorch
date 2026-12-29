# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion kernels the MLX backend can run in place of its own ops.

Each kernel is a Helion kernel body; ``capture.py`` wraps it with
``helion.kernel(fn, backend="metal")``, following the math of the MLX ops it
replaces. Each specializes every size and inner stride but the rows of the
call (``T``, and the ``hpg * T`` query rows) and the cache's slots, so that,
compiled with ``static_shapes=False``, one kernel serves every row and slot
count of a range (a shape-generic capture, ``generate_cache_kernels.py``). The attention partials accumulate in float32 but,
as flash attention kernels do, round the softmax weights to the values' dtype
before weighting them, where MLX's decode SDPA keeps them in float32; their
results agree with it to that rounding.
"""

from __future__ import annotations

import helion.language as hl
import torch

F32 = torch.float32
LOG2E = 1.44269504


def attention_combine(
    o: torch.Tensor, lse: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Merge the partials' chunks into out [G, hpg, T, D] (SDPA's
    [1, heads, T, D]), in its dtype: head g * hpg + j, partial row r = j * T + t."""
    chunks, g, r, d = o.size()
    _, hpg, b, _ = out.size()
    hl.specialize(chunks)
    hl.specialize(g)
    hl.specialize(d)
    hl.specialize(hpg)
    hl.specialize(o.stride(2))
    hl.specialize(o.stride(3))
    hl.specialize(lse.stride(2))
    hl.specialize(out.stride(2))
    hl.specialize(out.stride(3))
    o5 = o.view(chunks, g, hpg, b, d)
    lse4 = lse.view(chunks, g, hpg, b)
    for tile_g, tile_j, tile_t in hl.tile([g, hpg, b]):
        m = hl.full([tile_g, tile_j, tile_t], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_j, tile_t], dtype=F32)
        acc = hl.zeros([tile_g, tile_j, tile_t, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse4[tile_c.begin, tile_g, tile_j, tile_t]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, :, None]
                + w[:, :, :, None] * o5[tile_c.begin, tile_g, tile_j, tile_t, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_j, tile_t, :] = (
            acc / torch.where(wsum > 0, wsum, 1.0)[:, :, :, None]
        ).to(out.dtype)
    return out


def cache_flat_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a full-attention layer's staged buffer of
    the off-graph cache, where slot ``s`` holds position ``s``: q [G, R, D]
    (row r = j * T + t of head g * R / T + j), k, v [G, slots, D], pos [T] the
    queries' positions. The chunks split ``[0, pos[0] + T)``, so slots past it
    (capacity, or the suffix a rewind or overwrite leaves) are never read."""
    g, r, d = q.size()
    t = pos.size(0)
    # Every size and inner stride but q's rows and the cache's slots.
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(k.size(0))
    hl.specialize(k.size(2))
    hl.specialize(v.size(0))
    hl.specialize(v.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t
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


def cache_ring_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a sliding-window layer's staged ring of
    the off-graph cache, ``n`` slots with position ``p`` in slot ``p % n``.
    Row r (position ``pos[0] + r % T``) sees the keys at or before its
    position and after its position minus ``window``. The positions ``[begin,
    end)`` split into ``chunks - 1`` equal spans; a span that crosses the
    ring's end stops there and the last chunk takes the rest, so each chunk
    reads one run of slots inside the interval, and stale slots never enter a
    sum; ``chunks`` is at least 2.
    """
    g, r, d = q.size()
    n = k.size(1)
    t = pos.size(0)
    # Every size and inner stride but q's rows and the cache's slots.
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(k.size(0))
    hl.specialize(k.size(2))
    hl.specialize(v.size(0))
    hl.specialize(v.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    hl.specialize(window)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    spans = chunks - 1
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        start = pos[0]
        stop = start + t
        first = torch.where(start - window + 1 > 0, start - window + 1, 0)
        span = (stop - first + spans - 1) // spans
        wrap = (first // n + 1) * n  # the ring's end, as a position
        rest = tile_c.begin // spans  # 1 for the last chunk
        index = tile_c.begin + rest * ((wrap - first) // span - tile_c.begin)
        p = first + index * span
        q_end = torch.minimum(p + span, stop)
        crosses = (p < wrap) & (q_end > wrap)
        lo = p + rest * (wrap - p)
        hi_span = torch.where(crosses, wrap, q_end)
        hi = hi_span + rest * (torch.where(crosses, q_end, wrap) - hi_span)
        count = torch.where(hi > lo, hi - lo, 0)
        s0 = lo % n
        qpos = start + tile_r.index % t
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(s0, s0 + count):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32) * qk_scale
            kpos = tile_n.index + (lo - s0)
            seen = (kpos[None, :] <= qpos[:, None]) & (
                kpos[None, :] > qpos[:, None] - window
            )
            qk = torch.where(seen[None, :, :], qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            w = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(w, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, w.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse
