# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion source of the SM120 prefill attention over a global layer's NVFP4 KV pool, which Helion's BF16-KV attention plan serves in its NVFP4 mode.

The pool is the off-graph KV cache's NVFP4 storage in the batched-sequence layout
(``triton/kernels/nvfp4_kv.py``): each sequence keeps its keys and values in its own
column of a ``uint8 [rows, columns, H_kv, D/2 + D/16]`` storage, a global layer's
flat history, one packed row per token-head (``D/2`` bytes of E2M1 codes, element 2m
in the low nibble of byte m, then one E4M3 scale per 16 elements; the global scale is
1). ``nvfp4_pool_varlen_prefill_attention`` is ``bf16_kv_attention``'s varlen
spelling over such a pool, line for line, with each K and V tile decoded from the
packed rows (``nvfp4_tile``: ``e2m1(code) * fp32(e4m3(scale))``, exact in BF16): the
values ``triton::kv_scratch`` decodes, bit for bit, so the output is the BF16-KV
plan's over the decoded pool, with no BF16 scratch and no bound on the history's rows.
The step's segments come at run time from the int32 vectors ``q_start``, ``q_len``,
``kv_len`` and ``kv_base`` (``seq_info``'s columns, strided views of it), over the
storage as flat ``[rows * columns, H_kv, D/2 + D/16]`` rows, key ``p`` of a sequence
at row ``kv_base + p * stride``, where the row stride is read at run time (the cache's
physical columns: the columns field of ``seq_info``'s first row).

Helion's CuTe lowering (``helion._compiler.cute.nvfp4_pool_attention``, probed by
``plan_nvfp4_pool_attention``; ``nvfp4_pool_attention_sm120`` and
``plan_nvfp4_pool_attention_sm120`` before the plan's rename) proves this source op
for op and runs it as the BF16-KV plan's NVFP4 mode, so it must keep this structure,
the codes and scales as these views of the storage among it.
``nvfp4_pool_varlen_prefill_attention_module_source`` writes the score scale into the
source as a literal: the tensor-only form ``LowerHelionPass`` lowers.

Copied from Helion's ``helion/_testing/nvfp4_pool_attention.py``.
"""

from __future__ import annotations

import inspect
import math

import helion.language as hl
import torch


def e2m1_value(code: torch.Tensor) -> torch.Tensor:
    """The fp32 value of the E2M1 code in the low four bits of ``code``."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(torch.float32)
    subnormal = exponent == 0
    value = torch.where(
        subnormal,
        mantissa * 0.5,
        (1 << exponent).to(torch.float32) * 0.5 * (mantissa * 0.5 + 1.0),
    )
    return torch.where((code & 8) != 0, -value, value)


def nvfp4_tile(
    codes: torch.Tensor,
    scales: torch.Tensor,
    block: int,
    d: int,
) -> torch.Tensor:
    """The bf16 ``[block, d]`` tile of ``block`` packed rows given as their codes (uint8 ``[block, d // 2]``) and
    their blocks' scales (float8_e4m3fn ``[block, d // 16]``)."""
    c = codes.to(torch.int32)
    # (``unsqueeze``, not a ``[:, :, None]`` subscript, which Helion rewrites only in a kernel's own body)
    s = (
        scales.to(torch.float32)
        .unsqueeze(2)
        .expand(block, d // 16, 8)
        .reshape(block, d // 2)
    )
    lo = (e2m1_value(c & 15) * s).to(torch.bfloat16)
    hi = (e2m1_value(c >> 4) * s).to(torch.bfloat16)
    return hl.join(lo, hi).reshape(block, d)


def nvfp4_pool_varlen_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_start: torch.Tensor,
    q_len: torch.Tensor,
    kv_len: torch.Tensor,
    kv_base: torch.Tensor,
    kv_stride: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``nvfp4_pool_prefill_attention`` in the layout-agnostic spelling of
    ``bf16_kv_attention.bf16_kv_varlen_prefill_attention``: causal attention of ``q [Hq, Lq, D]`` bf16 over the NVFP4
    rows ``k`` / ``v`` ``uint8 [slots, Hkv, D/2 + D/16]`` (the storage seen as flat rows), a global layer's flat
    histories: key ``p`` of segment ``s`` is at row ``kv_base[s] + p * kv_stride[0]``; the segments come at run time
    from the int32 vectors ``q_start``, ``q_len``, ``kv_len`` and ``kv_base`` ``[S]`` (any strides below 2^31).  Rows
    no segment covers give zeros."""
    hq, lq, d = q.size()
    slots, hkv, width = hl.specialize(k.shape)
    hl.specialize(k.stride())
    hl.specialize(v.shape)
    hl.specialize(v.stride())
    (segments,) = hl.specialize(q_start.shape)
    hl.specialize(q_start.stride())
    hl.specialize(q_len.shape)
    hl.specialize(q_len.stride())
    hl.specialize(kv_len.shape)
    hl.specialize(kv_len.stride())
    hl.specialize(kv_base.shape)
    hl.specialize(kv_base.stride())
    hl.specialize(kv_stride.shape)
    hl.specialize(kv_stride.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    q4 = q.view(hkv, groups, lq, d)
    # a row's codes, then its blocks' E4M3 scales
    kc, ks = k[:, :, : d // 2], k[:, :, d // 2 :].view(torch.float8_e4m3fn)
    vc, vs = v[:, :, : d // 2], v[:, :, d // 2 :].view(torch.float8_e4m3fn)
    out = torch.zeros_like(q)  # the rows no segment covers
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_s, tile_m in hl.tile([hkv, segments, lq], block_size=[1, 1, None]):
        kvh = tile_h.begin
        seg = tile_s.begin
        bm = tile_m.block_size
        first = q_start[seg]
        rows_q = q_len[seg]
        base = kv_base[seg]
        stride = kv_stride[0]
        kv_end = kv_len[seg]
        q_offset = kv_end - rows_q
        qpos = q_offset + tile_m.index
        live = tile_m.index < rows_q  # the segment's rows
        qrow = first + tile_m.index  # their rows of the packed step
        qt = hl.load(
            q4, [kvh, slice(None), qrow, slice(None)], extra_mask=live[None, :, None]
        ).reshape(groups * bm, d)
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_end)
        start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):
            key = tile_n.index
            row = base + key * stride
            kt = nvfp4_tile(kc[row, kvh, :], ks[row, kvh, :], tile_n.block_size, d)
            qk = hl.dot(qt, kt.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            vt = nvfp4_tile(vc[row, kvh, :], vs[row, kvh, :], tile_n.block_size, d)
            acc = hl.dot(p.to(torch.bfloat16), vt, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        hl.store(
            o4,
            [kvh, slice(None), qrow, slice(None)],
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d),
            extra_mask=live[None, :, None],
        )
    return out


def nvfp4_pool_varlen_prefill_attention_module_source(scale: float) -> str:
    """The source of a module whose ``nvfp4_pool_varlen_prefill_attention(q, k, v, q_start, q_len, kv_len, kv_base,
    kv_stride)`` is ``nvfp4_pool_varlen_prefill_attention`` with the score scale written in as a literal, line for
    line otherwise (with ``nvfp4_tile`` and ``e2m1_value``): its tensor-only form."""
    if not math.isfinite(scale):
        raise ValueError(f"the score scale must be finite, not {scale}")
    source = inspect.getsource(nvfp4_pool_varlen_prefill_attention)
    for spelling, literal in (
        (
            "torch.Tensor,\n    scale: float,\n",
            "torch.Tensor,\n",
        ),
        ("(scale * 1.4426950408889634)", f"({float(scale)!r} * 1.4426950408889634)"),
    ):
        if source.count(spelling) != 1:
            raise RuntimeError(
                f"nvfp4_pool_varlen_prefill_attention's source has {source.count(spelling)} copies of {spelling!r}, "
                "which the tensor-only form replaces once"
            )
        source = source.replace(spelling, literal)
    helpers = "\n\n".join(inspect.getsource(f) for f in (e2m1_value, nvfp4_tile))
    return f"import torch\n\nimport helion.language as hl\n\n\n{helpers}\n\n{source}"
