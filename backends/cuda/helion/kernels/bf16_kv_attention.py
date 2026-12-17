# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion source of the SM120 BF16-KV prefill attention plan the attention swap calls (``helion/helion_attention_swap.py``).

GQA-packed prefill attention of one sequence over a BF16 KV pool in the
batched-sequence layout of the off-graph KV cache: each sequence keeps its keys
and values in its own column of a ``[rows, columns, H_kv, D]`` BF16 storage, at
row ``position % rows`` on a sliding-window layer (a ring) and at row
``position`` on a global layer (a flat history). The step's segment comes at
run time from the first row ``(0, q_len, col, kv_end)`` of ``seq_info``
(``triton/kernels/seq_info.py``): query row ``r < q_len`` is position
``kv_end - q_len + r`` and attends column ``col``; the rows past ``q_len`` give
zeros. These are ``triton::sdpa_varlen``'s semantics on BF16 storage for a step
of one segment (causal, per-query window, every storage row backed). One
program owns one kv head and a tile of query positions for all ``G = H_q /
H_kv`` q heads, so every K/V tile feeds the G heads.

Helion's CuTe lowering (``helion._compiler.cute.bf16_kv_attention``,
``bf16_kv_attention_sm120`` before the plan's rename) proves this source op
for op and replaces it with the whole-root SM120 plan, so it must keep this
structure. ``bf16_kv_prefill_attention_module_source`` writes
the window and the score scale into the source as literals: the tensor-only
form ``LowerHelionPass`` lowers (Helion kernels take no closures, and a
module's globals are read from the module itself, so the constants are the
source's).

Copied from Helion's ``helion/_testing/bf16_kv_attention.py`` at commit
47d2668ac, formatted to ExecuTorch's style. ExecuTorch keeps its
own copy, as it does the plan's T-range tables
(``helion_attention_swap.T_RANGE_CONFIGS``).
"""

from __future__ import annotations

import inspect
import math

import helion.language as hl
import torch


def bf16_kv_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]``
    bf16 over the BF16 pool ``k_cache`` / ``v_cache [rows, columns, Hkv, D]``.
    ``seq_info`` int32 ``[S, 4]`` is read at run time: its first row
    ``(0, q_len, col, kv_end)`` places query row ``r`` at position
    ``kv_end - q_len + r`` in column ``col``; it sees the keys below ``kv_end``
    (a global layer's flat history holds ``rows`` of them), back to
    ``window - 1`` positions earlier on a sliding layer, whose ring of ``rows``
    keeps key ``p`` at row ``p % rows``.  Rows ``r >= q_len`` give zeros.
    ``window`` is a compile-time constant (one kernel per layer kind).  Everything but the query length is
    specialized, so under ``static_shapes=False`` one binding serves every ``lq`` of a pool.
    """
    hq, lq, d = q.size()
    rows, columns, hkv, _ = hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.shape)
    hl.specialize(v_cache.stride())
    hl.specialize(seq_info.shape)
    hl.specialize(seq_info.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    kf = k_cache.view(rows * columns, hkv, d)
    vf = v_cache.view(rows * columns, hkv, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        qt = q4[kvh, :, tile_m, :].reshape(groups * bm, d)
        q_len = seq_info[0, 1]
        col = seq_info[0, 2]
        kv_len = seq_info[0, 3]  # kv_end
        q_offset = kv_len - q_len
        if window == 0:
            kv_len = torch.clamp(
                kv_len, max=rows
            )  # the flat history holds rows positions
        qpos = q_offset + tile_m.index
        live = tile_m.index < q_len  # the segment's rows
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of rows slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - rows),
                min=0,
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):
            key = tile_n.index
            slot = key % rows if window > 0 else key
            row = slot * columns + col
            k = kf[row, kvh, :]
            qk = hl.dot(qt, k.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
            if window > 0:
                visible = visible & (key[None, :] > qpos[:, None] - window)
            vis3 = (
                visible[None, :, :]
                .expand(groups, bm, tile_n.block_size)
                .reshape(groups * bm, tile_n.block_size)
            )
            qk = torch.where(vis3, qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            safe_m = torch.where(m_ij > float("-inf"), m_ij, 0.0)
            p = torch.exp2(qk - safe_m[:, None])
            alpha = torch.exp2(m_i - safe_m)
            l_i = l_i * alpha + torch.sum(p, -1)
            v = vf[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), v, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


def bf16_kv_prefill_attention_module_source(window: int, scale: float) -> str:
    """The source of a module whose ``bf16_kv_prefill_attention(q, k_cache, v_cache, seq_info)`` is
    ``bf16_kv_prefill_attention`` with the window and the score scale written in as literals, line for line
    otherwise: the tensor-only form of the kernel, for callers that pass tensors only (a program export that compiles
    each call with its config, for one)."""
    if not math.isfinite(scale):
        raise ValueError(f"the score scale must be finite, not {scale}")
    source = inspect.getsource(bf16_kv_prefill_attention)
    for spelling, literal in (
        ("    window: int,\n    scale: float,\n", ""),
        ("window = hl.specialize(window)", f"window = {int(window)!r}"),
        ("(scale * 1.4426950408889634)", f"({float(scale)!r} * 1.4426950408889634)"),
    ):
        if source.count(spelling) != 1:
            raise RuntimeError(
                f"bf16_kv_prefill_attention's source has {source.count(spelling)} "
                f"copies of {spelling!r}, which the tensor-only form replaces once"
            )
        source = source.replace(spelling, literal)
    return f"import torch\n\nimport helion.language as hl\n\n\n{source}"
