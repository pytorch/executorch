# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion kernels for ``mlx::packed_8da4w_linear_helion`` at a few rows, on
Metal: ``generate_packed_int4_kernels.py`` captures them at exact shapes.

They compute the 8da4w linear on INT8 activation codes given as exact FP16
integers ``xq`` [M, K] with FP32 row scales ``s`` [M] (the operator's
``activation_codes_fp16``, or ``w4a8_quant``'s), and on the operator's
unsigned INT4 weight codes (even k in the low nibble) read in place as int16
words, four codes a word, with the group's FP16 scale and offset:
``out = s * sum_k xq[k] * (q[k] + offset) * scale``, in BF16.

- ``w4a8_qmvc_v8_m<M>_r<R>``: matvecs of M rows (1 to 4), each thread R
  columns (4 or 8), the words read as ``w3 = codes.view(N / R, R, K / 4)``
  and the coefficients as ``[K / G, N / R, R]``.
- ``w4a8_qmve_v8_m1_r4``: the 1-row matvec quantizing the BF16 activation
  itself.
- ``w4a8_fragq``, ``w4a8_fragq2``, ``w4a8_fragq7``: fragment GEMMs, FP32 MMAs
  on the FP16 codes widened to FP32 and the weights dequantized in FP32, the
  words as ``[N, K / 4]`` and the coefficients group-major ``[K / G, N]``.
- ``w4a8_quant``: the per-token INT8 quantization of a BF16 activation, its
  codes as FP16 with an FP32 row scale.
- ``w4a8_quant_xsum128``: per-token INT8 quantization plus per-128-element
  FP32 activation-code sums for ``w4a8_fragq_fold``.
- ``w4a8_fragq_fold``: factored FP16-operand fragment GEMM folding per-tile
  FP32 offset and scale ``(d + xsum * off) * sc``.
- ``w4a8_quant_i8_g256``: per-token INT8 quantization to contiguous int8
  codes plus per-group (128 or 256) FP32 activation-code sums.
- ``w4a8_rmsnorm_quant_i8``: fused FP32 RMSNorm (eps=1e-5, BF16 output rounding)
  plus per-token INT8 quantization and per-group sums.
- ``w4a8_swiglu_gu_quant_i8``: fused FP32 SwiGLU on fused ``gate_up``
  ``[M, 2, ng, grp]`` plus per-token INT8 quantization and per-group sums.
- ``w4a8_i8_centered``: Metal 4 NAX GEMM (MPP or 16x16 fragment) on int8
  activation codes and unsigned 4-bit weight codes centered by -8, folding
  ``((d + 8 * xsum) + xsum * off) * sc`` per K tile."""

from __future__ import annotations

import helion.language as hl
import torch


def _rint_quotient(xv, s, inv):
    """ExecuTorch's per-token int8 code rint(fl(x / s)) without the division (an IEEE fp32 divide costs ~20 ALU ops
    on the M4, this ~8), exact for every bf16 x and fp16 row scale s = fp16(max(amax / 127, 2^-24)), with
    inv = fl(1 / s) computed once per row (an exact IEEE division).  The kernels divide amax by the constant 127,
    which Helion lowers to a multiply by fp32(1/127).

    Bounds.  Let t = x / s (real).  r = fl(x * inv) = t (1 + d1)(1 + d2), |d1|, |d2| <= 2^-24, so |r - t| <=
    |t| 2^-23 (1 + 2^-25).  s >= (amax / 127)(1 - 2^-11 - 2^-23) (fp16 rounding of a product rounded once more), so
    |t| <= 127 (1 + 2^-10) < 128 and |r - t| <= 2^-16.  Write x = X 2^a (|X| < 2^8, bf16) and s = S 2^b (0 < S <
    2^11, fp16, subnormals included).  For a half-integer h = (2n + 1) / 2, x - h s is an integer multiple of
    2^min(a, b - 1), so when nonzero |t - h| >= 2^min(a, b - 1) / s: >= 1 / (2S) > 2^-12 when b - 1 is the minimum,
    else >= 2^a / s > |t| / 256 >= 2^-9 for any t near a half-integer (|t| >= 0.5).  So a t that is not a
    half-integer lies more than 2^-12 from every half-integer, r is within 2^-16 of t, and fl(x / s) is within
    |t| 2^-24 <= 2^-17 of t: all three round to the same integer, rint(r) == rint(fl(x / s)).

    Ties.  t = h exactly iff x - h s == 0.  Then |r - t| <= 2^-16 gives floor(r) + 0.5 == h, h s is exact in fp32
    (odd 2h <= 255 has 8 bits, S 11), so x - h s rounds once and is 0 exactly at the tie and nonzero otherwise (the
    difference is a multiple of 2^min(a, b - 1) >= 2^-33 here, never a flushed subnormal), and fl(x / s) == h, whose
    rint ties to even as Metal's rint does.  So q = rint(tie ? h : r).

    Subnormal FP16 scales (s < 2^-14) can round amax / 127 down by up to 0.5 * 2^-24 (e.g. amax = 160 * 2^-24 ->
    s = 2^-24, |t| = 160), so clamp the rounded integer to [-127, 127] as quantize_per_token_int8 does.  In that
    regime |t| <= 190.5 < 256, so |r - t| < 2^-15 < 1 / (2S) <= |t - h| and h * s remains exact in fp32.
    """
    r = xv * inv
    h = torch.floor(r) + 0.5
    q = torch.round(torch.where(xv - h * s == 0.0, h, r))
    return torch.clamp(q, -127.0, 127.0)


def _scale_row(a):
    return (
        torch.clamp(a.amax(0) / 127.0, min=2.0**-24).to(torch.float16).to(torch.float32)
    )


def _amax_x8(a, x, row, first_a):
    for v in range(8):
        a = torch.maximum(
            a, torch.abs(hl.load(x, [row, first_a + v]).to(torch.float32))
        )
    return a


def _codes_row_x8(x, row, first, s, inv):
    """Row ``row``'s 8 codes of the lane's pack, each pre-scaled by 2^-(4 (v % 4)) for the in-place fields,
    and their sum."""
    qs = []
    xs = None
    for v in range(8):
        q = _rint_quotient(hl.load(x, [row, first + v]).to(torch.float32), s, inv)
        xs = q if xs is None else xs + q
        qs.append(q * (2.0 ** -((v % 4) * 4)))
    return qs, xs


def _dot_codes_x8(words, qs):
    """sum_v field_v(words) * qs[v] (the fields masked in place)."""
    dot = None
    for v in range(8):
        j, s_ = divmod(v * 4, 16)
        t = (words[j] & (0xF << s_)).to(torch.float32) * qs[v].unsqueeze(0)
        dot = t if dot is None else dot + t
    return dot


def w4a8_qmve_v8_m1_r4(
    x: torch.Tensor, w3: torch.Tensor, sc3: torch.Tensor, off3: torch.Tensor
) -> torch.Tensor:
    """The few-row 8da4w linear, rows (1) and each thread's columns (4) unrolled in the source, column by
    column: w3 = w16.view(N / 4, 4, K / 4), sc3 / off3 = sc / off .view(K / 256, N / 4, 4); out
    [M, N / 4, 4] (= [M, N]).  Lanes walk K in packs of 8 codes; per step each row's codes are computed
    once (exact rint(x / s), _rint_quotient) and reused by the 4 columns."""
    m, k = x.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 4], dtype=torch.bfloat16, device=x.device)
    for tile_g in hl.tile(ngrp):
        a0 = hl.zeros([bk], dtype=torch.float32)
        for tile_a in hl.tile(packs, block_size=bk):
            a0 = _amax_x8(a0, x, 0, tile_a.index * 8)
        s0 = _scale_row(a0)
        inv0 = 1.0 / s0
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_row_x8(x, 0, first, s0, inv0)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
    return out


def w4a8_fragq(
    xq: torch.Tensor,
    s: torch.Tensor,
    w16: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """The fragment GEMM on given codes: xq [M, K] half (exact integers) and the row scales s [M], so the
    activation is a widened 16-bit view (the transposed few-row fragment form); W dequantized per element in
    fp32, (q + off) * sc."""
    m, k = xq.size()
    n = w16.size(0)
    gs = k // sc.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            word = w16[tile_n, tile_k.index // 4].to(torch.int32) & 0xFFFF
            q = (word >> ((tile_k.index % 4) * 4)[None, :]) & 0xF
            grp = tile_k.index // gs
            deq = (q.to(torch.float32) + off[grp, tile_n].to(torch.float32).T) * sc[
                grp, tile_n
            ].to(torch.float32).T
            acc = torch.addmm(acc, xq[tile_m, tile_k].to(torch.float32), deq.T)
        out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
            torch.bfloat16
        )
    return out


def w4a8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ExecuTorch's per-token int8 quantization of x [M, K] bf16: codes as exact half integers xq [M, K] and the
    row scales s [M] fp32 (amax / 127 rounded to fp16); one row per program, the amax a lane-partial max over
    K reduced after the loop, codes by _rint_quotient (exact, no division)."""
    m, k = x.size()
    bk = hl.register_block_size(32, 4096)
    xq = torch.empty([m, k], dtype=torch.float16, device=x.device)
    s_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m, block_size=1):
        amax_l = hl.zeros([tile_m, bk], dtype=torch.float32)
        for ta in hl.tile(k, block_size=bk):
            amax_l = torch.maximum(amax_l, torch.abs(x[tile_m, ta].to(torch.float32)))
        s = (
            torch.clamp(amax_l.amax(1) / 127.0, min=2.0**-24)
            .to(torch.float16)
            .to(torch.float32)
        )
        s2 = s[:, None]
        inv2 = 1.0 / s2
        for tk in hl.tile(k, block_size=bk):
            xq[tile_m, tk] = _rint_quotient(
                x[tile_m, tk].to(torch.float32), s2, inv2
            ).to(torch.float16)
        s_out[tile_m] = s
    return xq, s_out


def w4a8_quant_xsum128(
    x3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token int8 quantization of x reshaped as [M, K // 128, 128] bf16:
    returns FP16 integer codes xq3 [M, K // 128, 128], FP32 row scales s_out [M],
    and FP32 per-128-element code sums xsum [M, K // 128] for factored affine
    fragment matmuls (``w4a8_fragq_fold``)."""
    m, nc, _ = x3.size()
    bc = hl.register_block_size(1, 32)
    xq3 = torch.empty([m, nc, 128], dtype=torch.float16, device=x3.device)
    s_out = torch.empty([m], dtype=torch.float32, device=x3.device)
    xsum = torch.empty([m, nc], dtype=torch.float32, device=x3.device)
    for tile_m in hl.tile(m, block_size=1):
        amax_l = hl.zeros([tile_m, bc, 128], dtype=torch.float32)
        for tc in hl.tile(nc, block_size=bc):
            amax_l = torch.maximum(
                amax_l, torch.abs(x3[tile_m, tc, :].to(torch.float32))
            )
        s = (
            torch.clamp(amax_l.amax(-1).amax(-1) / 127.0, min=2.0**-24)
            .to(torch.float16)
            .to(torch.float32)
        )
        s3 = s[:, None, None]
        inv3 = 1.0 / s3
        for tc in hl.tile(nc, block_size=bc):
            q = _rint_quotient(x3[tile_m, tc, :].to(torch.float32), s3, inv3)
            xq3[tile_m, tc, :] = q.to(torch.float16)
            xsum[tile_m, tc] = q.sum(-1)
        s_out[tile_m] = s
    return xq3, s_out, xsum


def w4a8_fragq_fold(
    xq: torch.Tensor,
    s: torch.Tensor,
    xsum: torch.Tensor,
    w16: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """Factored affine 8da4w fragment matmul: each ``tile_xs``-wide K tile runs
    an exact FP16-operand dot ``xq @ q.T`` into FP32 (both 8-bit activation
    codes and 4-bit weight codes are exact in FP16), then folds per-group FP32
    offset and scale ``acc + (d + xsum * off) * sc`` once per K tile. Folding
    the offset before scaling avoids intermediate FP32 cancellation error, is
    zero-weight-group safe, and preserves subnormal offsets."""
    m, k = xq.size()
    n = w16.size(0)
    gs = k // sc.size(0)
    tile_xs = k // xsum.size(1)
    assert k % tile_xs == 0 and gs % tile_xs == 0
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=tile_xs):
            word = w16[tile_n, tile_k.index // 4].to(torch.int32)
            q = ((word >> ((tile_k.index % 4) * 4)[None, :]) & 0xF).to(torch.float16)
            d = hl.dot(xq[tile_m, tile_k], q.T, out_dtype=torch.float32)
            g = tile_k.begin // gs
            scg = sc[g, tile_n].to(torch.float32)
            offg = off[g, tile_n].to(torch.float32)
            xs = xsum[tile_m, tile_k.begin // tile_xs]
            acc = acc + (d + xs[:, None] * offg[None, :]) * scg[None, :]
        out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
            torch.bfloat16
        )
    return out


def w4a8_quant_i8_g256(
    x3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token INT8 quantization of ``x`` reshaped as ``[M, K // G, G]``
    BF16 (e.g. ``G = 128`` or ``256``): returns contiguous int8 codes ``xq3``
    ``[M, ng, G]``, FP32 row scales ``s_out`` ``[M]``, and FP32 per-group code
    sums ``xsum`` ``[M, ng]`` for centered INT8 NAX GEMMs (``w4a8_i8_centered``)."""
    m, ng, grp = x3.size()
    bg = hl.register_block_size(1, 32)
    xq3 = torch.empty([m, ng, grp], dtype=torch.int8, device=x3.device)
    s_out = torch.empty([m], dtype=torch.float32, device=x3.device)
    xsum = torch.empty([m, ng], dtype=torch.float32, device=x3.device)
    for tile_m in hl.tile(m, block_size=1):
        amax_l = hl.zeros([tile_m, bg, grp], dtype=torch.float32)
        for tg in hl.tile(ng, block_size=bg):
            amax_l = torch.maximum(
                amax_l, torch.abs(x3[tile_m, tg, :].to(torch.float32))
            )
        s = (
            torch.clamp(amax_l.amax(-1).amax(-1) / 127.0, min=2.0**-24)
            .to(torch.float16)
            .to(torch.float32)
        )
        s3 = s[:, None, None]
        inv3 = 1.0 / s3
        for tg in hl.tile(ng, block_size=bg):
            q = _rint_quotient(x3[tile_m, tg, :].to(torch.float32), s3, inv3)
            xq3[tile_m, tg, :] = q.to(torch.int8)
            xsum[tile_m, tg] = q.sum(-1)
        s_out[tile_m] = s
    return xq3, s_out, xsum


def w4a8_rmsnorm_quant_i8(
    x3: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused FP32 RMSNorm (eps=1e-5, BF16 output rounding) + per-token INT8
    quantization of ``x`` reshaped as ``[M, K // G, G]`` BF16 with FP32 norm
    gain ``w2`` ``[K // G, G]``: returns ``(xq3, s_out, xsum)`` matching
    ``w4a8_quant_i8_g256(rms_norm(x.float(), w, 1e-5).bfloat16())``."""
    m, ng, grp = x3.size()
    k_f = float(ng * grp)
    bg = hl.register_block_size(1, 32)
    xq3 = torch.empty([m, ng, grp], dtype=torch.int8, device=x3.device)
    s_out = torch.empty([m], dtype=torch.float32, device=x3.device)
    xsum = torch.empty([m, ng], dtype=torch.float32, device=x3.device)
    for tile_m in hl.tile(m, block_size=1):
        ss_l = hl.zeros([tile_m, bg, grp], dtype=torch.float32)
        amax_l = hl.zeros([tile_m, bg, grp], dtype=torch.float32)
        for tg in hl.tile(ng, block_size=bg):
            xf = x3[tile_m, tg, :].to(torch.float32)
            wf = w2[tg, :][None, :, :]
            ss_l = ss_l + xf * xf
            amax_l = torch.maximum(amax_l, torch.abs(xf * wf))
        inv_rms = torch.rsqrt(ss_l.sum(-1).sum(-1) / k_f + 1e-5)
        amax_y = (
            (amax_l.amax(-1).amax(-1) * inv_rms).to(torch.bfloat16).to(torch.float32)
        )
        s = (
            torch.clamp(amax_y / 127.0, min=2.0**-24)
            .to(torch.float16)
            .to(torch.float32)
        )
        inv_rms3 = inv_rms[:, None, None]
        s3 = s[:, None, None]
        inv3 = 1.0 / s3
        for tg in hl.tile(ng, block_size=bg):
            xf = x3[tile_m, tg, :].to(torch.float32)
            wf = w2[tg, :][None, :, :]
            yf = (xf * inv_rms3 * wf).to(torch.bfloat16).to(torch.float32)
            q = _rint_quotient(yf, s3, inv3)
            xq3[tile_m, tg, :] = q.to(torch.int8)
            xsum[tile_m, tg] = q.sum(-1)
        s_out[tile_m] = s
    return xq3, s_out, xsum


def w4a8_swiglu_gu_quant_i8(
    gu4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused FP32 SwiGLU (``(g * sigmoid(g) * u).bfloat16()``) + per-token
    INT8 quantization directly on fused ``gate_up`` reshaped as
    ``[M, 2, K // G, G]`` BF16: returns ``(xq3, s_out, xsum)`` bit-exact with
    unfused FP32 SwiGLU followed by ``w4a8_quant_i8_g256``."""
    m, _two, ng, grp = gu4.size()
    bg = hl.register_block_size(1, 32)
    xq3 = torch.empty([m, ng, grp], dtype=torch.int8, device=gu4.device)
    s_out = torch.empty([m], dtype=torch.float32, device=gu4.device)
    xsum = torch.empty([m, ng], dtype=torch.float32, device=gu4.device)
    for tile_m in hl.tile(m, block_size=1):
        amax_l = hl.zeros([tile_m, bg, grp], dtype=torch.float32)
        for tg in hl.tile(ng, block_size=bg):
            gf = gu4[tile_m, 0, tg, :].to(torch.float32)
            uf = gu4[tile_m, 1, tg, :].to(torch.float32)
            yf = (gf * torch.sigmoid(gf) * uf).to(torch.bfloat16).to(torch.float32)
            amax_l = torch.maximum(amax_l, torch.abs(yf))
        s = (
            torch.clamp(amax_l.amax(-1).amax(-1) / 127.0, min=2.0**-24)
            .to(torch.float16)
            .to(torch.float32)
        )
        s3 = s[:, None, None]
        inv3 = 1.0 / s3
        for tg in hl.tile(ng, block_size=bg):
            gf = gu4[tile_m, 0, tg, :].to(torch.float32)
            uf = gu4[tile_m, 1, tg, :].to(torch.float32)
            yf = (gf * torch.sigmoid(gf) * uf).to(torch.bfloat16).to(torch.float32)
            q = _rint_quotient(yf, s3, inv3)
            xq3[tile_m, tg, :] = q.to(torch.int8)
            xsum[tile_m, tg] = q.sum(-1)
        s_out[tile_m] = s
    return xq3, s_out, xsum


def w4a8_i8_centered(
    xq: torch.Tensor,
    s: torch.Tensor,
    xsum: torch.Tensor,
    w_u8: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """Metal 4 NAX 8da4w GEMM (MPP or 16x16 fragment) on contiguous int8
    activation codes ``xq`` and unsigned 4-bit weight codes ``w_u8`` centered
    by -8 (``(nib - 8).to(torch.int8)``). Restores the exact unsigned integer
    dot ``udot = d + 8 * xsum`` before folding per-group FP32 offset and scale
    ``acc + (udot + xsum * off) * sc`` once per K tile (``tile_xs = k //
    xsum.size(1)``, dividing ``gs``) so every FP16 offset (down to
    ``-2**-24``) and zero-weight group is preserved."""
    m, k = xq.size()
    n = w_u8.size(0)
    gs = k // sc.size(0)
    tile_xs = k // xsum.size(1)
    assert k % gs == 0 and gs % tile_xs == 0
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=tile_xs):
            byte = w_u8[tile_n, tile_k.index // 2].to(torch.int32)
            nib = (byte >> ((tile_k.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(
                xq[tile_m, tile_k],
                (nib - 8).to(torch.int8).T,
                out_dtype=torch.int32,
            ).to(torch.float32)
            g = tile_k.begin // gs
            scg = sc[g, tile_n].to(torch.float32)
            offg = off[g, tile_n].to(torch.float32)
            xs = xsum[tile_m, tile_k.begin // tile_xs]
            udot = d + 8.0 * xs[:, None]
            acc = acc + (udot + xs[:, None] * offg[None, :]) * scg[None, :]
        out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
            torch.bfloat16
        )
    return out


def w4a8_fragq2(
    xq: torch.Tensor,
    s: torch.Tensor,
    w16: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """w4a8_fragq with a cheaper W decode: a word's four codes read in place from its int16 (the sign extension
    falls outside every code's 4 bits, so no & 0xFFFF), and (q + off) * sc as one fma, q * sc + off * sc, whose
    off * sc the element loop shares across a group's K positions.
    """
    m, k = xq.size()
    n = w16.size(0)
    gs = k // sc.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            word = w16[tile_n, tile_k.index // 4].to(torch.int32)
            q = (word >> ((tile_k.index % 4) * 4)[None, :]) & 0xF
            grp = tile_k.index // gs
            scg = sc[grp, tile_n].to(torch.float32).T
            bias = off[grp, tile_n].to(torch.float32).T * scg
            deq = q.to(torch.float32) * scg + bias
            acc = torch.addmm(acc, xq[tile_m, tile_k].to(torch.float32), deq.T)
        out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
            torch.bfloat16
        )
    return out


def _codes_given_x8(xq, row, first):
    """Row ``row``'s 8 given codes of the lane's pack (half), each pre-scaled by 2^-(4 (v % 4)) for the in-place
    fields, and their sum."""
    qs = []
    xs = None
    for v in range(8):
        q = hl.load(xq, [row, first + v]).to(torch.float32)
        xs = q if xs is None else xs + q
        qs.append(q * (2.0 ** -((v % 4) * 4)))
    return qs, xs


def w4a8_qmvc_v8_m2_r8(
    xq: torch.Tensor,
    s: torch.Tensor,
    w3: torch.Tensor,
    sc3: torch.Tensor,
    off3: torch.Tensor,
) -> torch.Tensor:
    """The 2-row matvec on given codes (xq [M, K] half codes, s [M] row scales), each thread 8 columns: a
    column-major dot of 8 masked fields per word pair, with no amax prologue or rint quotient in the kernel.
    """
    m, k = xq.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 8], dtype=torch.bfloat16, device=xq.device)
    for tile_g in hl.tile(ngrp):
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_given_x8(xq, 0, first)
            q1, xs1 = _codes_given_x8(xq, 1, first)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            acc1_0 = acc1_0 + (_dot_codes_x8(wd0, q1) + ofl0 * xs1.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            acc1_1 = acc1_1 + (_dot_codes_x8(wd1, q1) + ofl1 * xs1.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            acc1_2 = acc1_2 + (_dot_codes_x8(wd2, q1) + ofl2 * xs1.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
            acc1_3 = acc1_3 + (_dot_codes_x8(wd3, q1) + ofl3 * xs1.unsqueeze(0)) * scl3
            wd4 = [
                w3[tile_g, 4, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl4 = sc3[grp, tile_g, 4].to(torch.float32).T
            ofl4 = off3[grp, tile_g, 4].to(torch.float32).T
            acc0_4 = acc0_4 + (_dot_codes_x8(wd4, q0) + ofl4 * xs0.unsqueeze(0)) * scl4
            acc1_4 = acc1_4 + (_dot_codes_x8(wd4, q1) + ofl4 * xs1.unsqueeze(0)) * scl4
            wd5 = [
                w3[tile_g, 5, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl5 = sc3[grp, tile_g, 5].to(torch.float32).T
            ofl5 = off3[grp, tile_g, 5].to(torch.float32).T
            acc0_5 = acc0_5 + (_dot_codes_x8(wd5, q0) + ofl5 * xs0.unsqueeze(0)) * scl5
            acc1_5 = acc1_5 + (_dot_codes_x8(wd5, q1) + ofl5 * xs1.unsqueeze(0)) * scl5
            wd6 = [
                w3[tile_g, 6, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl6 = sc3[grp, tile_g, 6].to(torch.float32).T
            ofl6 = off3[grp, tile_g, 6].to(torch.float32).T
            acc0_6 = acc0_6 + (_dot_codes_x8(wd6, q0) + ofl6 * xs0.unsqueeze(0)) * scl6
            acc1_6 = acc1_6 + (_dot_codes_x8(wd6, q1) + ofl6 * xs1.unsqueeze(0)) * scl6
            wd7 = [
                w3[tile_g, 7, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl7 = sc3[grp, tile_g, 7].to(torch.float32).T
            ofl7 = off3[grp, tile_g, 7].to(torch.float32).T
            acc0_7 = acc0_7 + (_dot_codes_x8(wd7, q0) + ofl7 * xs0.unsqueeze(0)) * scl7
            acc1_7 = acc1_7 + (_dot_codes_x8(wd7, q1) + ofl7 * xs1.unsqueeze(0)) * scl7
        s0 = hl.load(s, [0])
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 4] = (acc0_4.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 5] = (acc0_5.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 6] = (acc0_6.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 7] = (acc0_7.sum(1) * s0).to(torch.bfloat16)
        s1 = hl.load(s, [1])
        out[1, tile_g, 0] = (acc1_0.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 1] = (acc1_1.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 2] = (acc1_2.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 3] = (acc1_3.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 4] = (acc1_4.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 5] = (acc1_5.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 6] = (acc1_6.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 7] = (acc1_7.sum(1) * s1).to(torch.bfloat16)
    return out


def w4a8_qmvc_v8_m3_r8(
    xq: torch.Tensor,
    s: torch.Tensor,
    w3: torch.Tensor,
    sc3: torch.Tensor,
    off3: torch.Tensor,
) -> torch.Tensor:
    """The 3-row matvec on given codes (xq [M, K] half codes, s [M] row scales), each thread 8 columns: a
    column-major dot of 8 masked fields per word pair, with no amax prologue or rint quotient in the kernel.
    """
    m, k = xq.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 8], dtype=torch.bfloat16, device=xq.device)
    for tile_g in hl.tile(ngrp):
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_given_x8(xq, 0, first)
            q1, xs1 = _codes_given_x8(xq, 1, first)
            q2, xs2 = _codes_given_x8(xq, 2, first)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            acc1_0 = acc1_0 + (_dot_codes_x8(wd0, q1) + ofl0 * xs1.unsqueeze(0)) * scl0
            acc2_0 = acc2_0 + (_dot_codes_x8(wd0, q2) + ofl0 * xs2.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            acc1_1 = acc1_1 + (_dot_codes_x8(wd1, q1) + ofl1 * xs1.unsqueeze(0)) * scl1
            acc2_1 = acc2_1 + (_dot_codes_x8(wd1, q2) + ofl1 * xs2.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            acc1_2 = acc1_2 + (_dot_codes_x8(wd2, q1) + ofl2 * xs1.unsqueeze(0)) * scl2
            acc2_2 = acc2_2 + (_dot_codes_x8(wd2, q2) + ofl2 * xs2.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
            acc1_3 = acc1_3 + (_dot_codes_x8(wd3, q1) + ofl3 * xs1.unsqueeze(0)) * scl3
            acc2_3 = acc2_3 + (_dot_codes_x8(wd3, q2) + ofl3 * xs2.unsqueeze(0)) * scl3
            wd4 = [
                w3[tile_g, 4, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl4 = sc3[grp, tile_g, 4].to(torch.float32).T
            ofl4 = off3[grp, tile_g, 4].to(torch.float32).T
            acc0_4 = acc0_4 + (_dot_codes_x8(wd4, q0) + ofl4 * xs0.unsqueeze(0)) * scl4
            acc1_4 = acc1_4 + (_dot_codes_x8(wd4, q1) + ofl4 * xs1.unsqueeze(0)) * scl4
            acc2_4 = acc2_4 + (_dot_codes_x8(wd4, q2) + ofl4 * xs2.unsqueeze(0)) * scl4
            wd5 = [
                w3[tile_g, 5, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl5 = sc3[grp, tile_g, 5].to(torch.float32).T
            ofl5 = off3[grp, tile_g, 5].to(torch.float32).T
            acc0_5 = acc0_5 + (_dot_codes_x8(wd5, q0) + ofl5 * xs0.unsqueeze(0)) * scl5
            acc1_5 = acc1_5 + (_dot_codes_x8(wd5, q1) + ofl5 * xs1.unsqueeze(0)) * scl5
            acc2_5 = acc2_5 + (_dot_codes_x8(wd5, q2) + ofl5 * xs2.unsqueeze(0)) * scl5
            wd6 = [
                w3[tile_g, 6, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl6 = sc3[grp, tile_g, 6].to(torch.float32).T
            ofl6 = off3[grp, tile_g, 6].to(torch.float32).T
            acc0_6 = acc0_6 + (_dot_codes_x8(wd6, q0) + ofl6 * xs0.unsqueeze(0)) * scl6
            acc1_6 = acc1_6 + (_dot_codes_x8(wd6, q1) + ofl6 * xs1.unsqueeze(0)) * scl6
            acc2_6 = acc2_6 + (_dot_codes_x8(wd6, q2) + ofl6 * xs2.unsqueeze(0)) * scl6
            wd7 = [
                w3[tile_g, 7, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl7 = sc3[grp, tile_g, 7].to(torch.float32).T
            ofl7 = off3[grp, tile_g, 7].to(torch.float32).T
            acc0_7 = acc0_7 + (_dot_codes_x8(wd7, q0) + ofl7 * xs0.unsqueeze(0)) * scl7
            acc1_7 = acc1_7 + (_dot_codes_x8(wd7, q1) + ofl7 * xs1.unsqueeze(0)) * scl7
            acc2_7 = acc2_7 + (_dot_codes_x8(wd7, q2) + ofl7 * xs2.unsqueeze(0)) * scl7
        s0 = hl.load(s, [0])
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 4] = (acc0_4.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 5] = (acc0_5.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 6] = (acc0_6.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 7] = (acc0_7.sum(1) * s0).to(torch.bfloat16)
        s1 = hl.load(s, [1])
        out[1, tile_g, 0] = (acc1_0.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 1] = (acc1_1.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 2] = (acc1_2.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 3] = (acc1_3.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 4] = (acc1_4.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 5] = (acc1_5.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 6] = (acc1_6.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 7] = (acc1_7.sum(1) * s1).to(torch.bfloat16)
        s2 = hl.load(s, [2])
        out[2, tile_g, 0] = (acc2_0.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 1] = (acc2_1.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 2] = (acc2_2.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 3] = (acc2_3.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 4] = (acc2_4.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 5] = (acc2_5.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 6] = (acc2_6.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 7] = (acc2_7.sum(1) * s2).to(torch.bfloat16)
    return out


def w4a8_qmvc_v8_m1_r8(
    xq: torch.Tensor,
    s: torch.Tensor,
    w3: torch.Tensor,
    sc3: torch.Tensor,
    off3: torch.Tensor,
) -> torch.Tensor:
    """The 1-row matvec on given codes (xq [M, K] half codes, s [M] row scales), each thread 8 columns: a
    column-major dot of 8 masked fields per word pair, with no amax prologue or rint quotient in the kernel.
    """
    m, k = xq.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 8], dtype=torch.bfloat16, device=xq.device)
    for tile_g in hl.tile(ngrp):
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_4 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_5 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_6 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_7 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_given_x8(xq, 0, first)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
            wd4 = [
                w3[tile_g, 4, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl4 = sc3[grp, tile_g, 4].to(torch.float32).T
            ofl4 = off3[grp, tile_g, 4].to(torch.float32).T
            acc0_4 = acc0_4 + (_dot_codes_x8(wd4, q0) + ofl4 * xs0.unsqueeze(0)) * scl4
            wd5 = [
                w3[tile_g, 5, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl5 = sc3[grp, tile_g, 5].to(torch.float32).T
            ofl5 = off3[grp, tile_g, 5].to(torch.float32).T
            acc0_5 = acc0_5 + (_dot_codes_x8(wd5, q0) + ofl5 * xs0.unsqueeze(0)) * scl5
            wd6 = [
                w3[tile_g, 6, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl6 = sc3[grp, tile_g, 6].to(torch.float32).T
            ofl6 = off3[grp, tile_g, 6].to(torch.float32).T
            acc0_6 = acc0_6 + (_dot_codes_x8(wd6, q0) + ofl6 * xs0.unsqueeze(0)) * scl6
            wd7 = [
                w3[tile_g, 7, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl7 = sc3[grp, tile_g, 7].to(torch.float32).T
            ofl7 = off3[grp, tile_g, 7].to(torch.float32).T
            acc0_7 = acc0_7 + (_dot_codes_x8(wd7, q0) + ofl7 * xs0.unsqueeze(0)) * scl7
        s0 = hl.load(s, [0])
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 4] = (acc0_4.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 5] = (acc0_5.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 6] = (acc0_6.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 7] = (acc0_7.sum(1) * s0).to(torch.bfloat16)
    return out


def w4a8_qmvc_v8_m1_r4(
    xq: torch.Tensor,
    s: torch.Tensor,
    w3: torch.Tensor,
    sc3: torch.Tensor,
    off3: torch.Tensor,
) -> torch.Tensor:
    """The 1-row matvec on given codes (xq [M, K] half codes, s [M] row scales), each thread 4 columns: a
    column-major dot of 8 masked fields per word pair, with no amax prologue or rint quotient in the kernel.
    """
    m, k = xq.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 4], dtype=torch.bfloat16, device=xq.device)
    for tile_g in hl.tile(ngrp):
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_given_x8(xq, 0, first)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
        s0 = hl.load(s, [0])
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
    return out


def w4a8_qmvc_v8_m4_r4(
    xq: torch.Tensor,
    s: torch.Tensor,
    w3: torch.Tensor,
    sc3: torch.Tensor,
    off3: torch.Tensor,
) -> torch.Tensor:
    """The 4-row matvec on given codes (xq [M, K] half codes, s [M] row scales), each thread 4 columns: a
    column-major dot of 8 masked fields per word pair, with no amax prologue or rint quotient in the kernel.
    """
    m, k = xq.size()
    ngrp = w3.size(0)
    ng = sc3.size(0)
    packs = k // 8
    per_group = (k // ng) // 8
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, ngrp, 4], dtype=torch.bfloat16, device=xq.device)
    for tile_g in hl.tile(ngrp):
        acc0_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc0_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc1_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc2_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc3_0 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc3_1 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc3_2 = hl.zeros([tile_g, bk], dtype=torch.float32)
        acc3_3 = hl.zeros([tile_g, bk], dtype=torch.float32)
        for tile_k in hl.tile(packs, block_size=bk):
            first = tile_k.index * 8
            first_w = tile_k.index * 2
            grp = tile_k.index // per_group
            q0, xs0 = _codes_given_x8(xq, 0, first)
            q1, xs1 = _codes_given_x8(xq, 1, first)
            q2, xs2 = _codes_given_x8(xq, 2, first)
            q3, xs3 = _codes_given_x8(xq, 3, first)
            wd0 = [
                w3[tile_g, 0, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl0 = sc3[grp, tile_g, 0].to(torch.float32).T
            ofl0 = off3[grp, tile_g, 0].to(torch.float32).T
            acc0_0 = acc0_0 + (_dot_codes_x8(wd0, q0) + ofl0 * xs0.unsqueeze(0)) * scl0
            acc1_0 = acc1_0 + (_dot_codes_x8(wd0, q1) + ofl0 * xs1.unsqueeze(0)) * scl0
            acc2_0 = acc2_0 + (_dot_codes_x8(wd0, q2) + ofl0 * xs2.unsqueeze(0)) * scl0
            acc3_0 = acc3_0 + (_dot_codes_x8(wd0, q3) + ofl0 * xs3.unsqueeze(0)) * scl0
            wd1 = [
                w3[tile_g, 1, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl1 = sc3[grp, tile_g, 1].to(torch.float32).T
            ofl1 = off3[grp, tile_g, 1].to(torch.float32).T
            acc0_1 = acc0_1 + (_dot_codes_x8(wd1, q0) + ofl1 * xs0.unsqueeze(0)) * scl1
            acc1_1 = acc1_1 + (_dot_codes_x8(wd1, q1) + ofl1 * xs1.unsqueeze(0)) * scl1
            acc2_1 = acc2_1 + (_dot_codes_x8(wd1, q2) + ofl1 * xs2.unsqueeze(0)) * scl1
            acc3_1 = acc3_1 + (_dot_codes_x8(wd1, q3) + ofl1 * xs3.unsqueeze(0)) * scl1
            wd2 = [
                w3[tile_g, 2, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl2 = sc3[grp, tile_g, 2].to(torch.float32).T
            ofl2 = off3[grp, tile_g, 2].to(torch.float32).T
            acc0_2 = acc0_2 + (_dot_codes_x8(wd2, q0) + ofl2 * xs0.unsqueeze(0)) * scl2
            acc1_2 = acc1_2 + (_dot_codes_x8(wd2, q1) + ofl2 * xs1.unsqueeze(0)) * scl2
            acc2_2 = acc2_2 + (_dot_codes_x8(wd2, q2) + ofl2 * xs2.unsqueeze(0)) * scl2
            acc3_2 = acc3_2 + (_dot_codes_x8(wd2, q3) + ofl2 * xs3.unsqueeze(0)) * scl2
            wd3 = [
                w3[tile_g, 3, first_w + j].to(torch.int32) for j in hl.static_range(2)
            ]
            scl3 = sc3[grp, tile_g, 3].to(torch.float32).T
            ofl3 = off3[grp, tile_g, 3].to(torch.float32).T
            acc0_3 = acc0_3 + (_dot_codes_x8(wd3, q0) + ofl3 * xs0.unsqueeze(0)) * scl3
            acc1_3 = acc1_3 + (_dot_codes_x8(wd3, q1) + ofl3 * xs1.unsqueeze(0)) * scl3
            acc2_3 = acc2_3 + (_dot_codes_x8(wd3, q2) + ofl3 * xs2.unsqueeze(0)) * scl3
            acc3_3 = acc3_3 + (_dot_codes_x8(wd3, q3) + ofl3 * xs3.unsqueeze(0)) * scl3
        s0 = hl.load(s, [0])
        out[0, tile_g, 0] = (acc0_0.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 1] = (acc0_1.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 2] = (acc0_2.sum(1) * s0).to(torch.bfloat16)
        out[0, tile_g, 3] = (acc0_3.sum(1) * s0).to(torch.bfloat16)
        s1 = hl.load(s, [1])
        out[1, tile_g, 0] = (acc1_0.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 1] = (acc1_1.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 2] = (acc1_2.sum(1) * s1).to(torch.bfloat16)
        out[1, tile_g, 3] = (acc1_3.sum(1) * s1).to(torch.bfloat16)
        s2 = hl.load(s, [2])
        out[2, tile_g, 0] = (acc2_0.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 1] = (acc2_1.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 2] = (acc2_2.sum(1) * s2).to(torch.bfloat16)
        out[2, tile_g, 3] = (acc2_3.sum(1) * s2).to(torch.bfloat16)
        s3 = hl.load(s, [3])
        out[3, tile_g, 0] = (acc3_0.sum(1) * s3).to(torch.bfloat16)
        out[3, tile_g, 1] = (acc3_1.sum(1) * s3).to(torch.bfloat16)
        out[3, tile_g, 2] = (acc3_2.sum(1) * s3).to(torch.bfloat16)
        out[3, tile_g, 3] = (acc3_3.sum(1) * s3).to(torch.bfloat16)
    return out


def w4a8_fragq7(
    xq: torch.Tensor,
    s: torch.Tensor,
    w16: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """w4a8_fragq2 with the code converted by its bits instead of an integer-to-float conversion: (word >> 4j) & 15
    | 0x6400 read as an fp16 is exactly 1024 + q, whose widening to fp32 the GPU does as an operand conversion,
    and the 1024 folds into the group's bias: (1024 + q) * sc + (off - 1024) * sc (off - 1024 is exact in fp32).
    """
    m, k = xq.size()
    n = w16.size(0)
    gs = k // sc.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            word = w16[tile_n, tile_k.index // 4].to(torch.int32)
            bits = ((word >> ((tile_k.index % 4) * 4)[None, :]) & 0xF) | 0x6400
            h = bits.to(torch.int16).view(torch.float16)
            grp = tile_k.index // gs
            scg = sc[grp, tile_n].to(torch.float32).T
            bias = (off[grp, tile_n].to(torch.float32).T - 1024.0) * scg
            deq = h.to(torch.float32) * scg + bias
            acc = torch.addmm(acc, xq[tile_m, tile_k].to(torch.float32), deq.T)
        out[tile_m, tile_n] = (acc * s[tile_m].to(torch.float32)[:, None]).to(
            torch.bfloat16
        )
    return out


def w4a8_quant_groups(
    x4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """INT8 codes of the activation ``x4`` ([M, K / 256, 32, 8], each group of
    256 as 32 lanes of 8), each row's FP16 scale ``max(amax / 127, 2 ** -24)``
    and each group's code sum, in one launch."""
    m, ng, lanes, per = x4.shape
    bm = hl.register_block_size(1, ng)
    bg = hl.register_block_size(1, ng)
    xq = torch.empty([m, ng, lanes, per], dtype=torch.int8, device=x4.device)
    sx = torch.empty([m], dtype=torch.float16, device=x4.device)
    xs = torch.empty([m, ng], dtype=torch.float32, device=x4.device)
    for tm in hl.tile(m, block_size=1):
        acc = hl.zeros([tm, bm, lanes], dtype=torch.float32)
        for tr in hl.tile(ng, block_size=bm):
            for v in hl.static_range(per):
                acc = torch.maximum(acc, torch.abs(x4[tm, tr, :, v].to(torch.float32)))
        row = torch.amax(torch.amax(acc, dim=-1), dim=-1)
        sc = torch.clamp(row / 127.0, min=2.0**-24).to(torch.float16)
        scf = sc.to(torch.float32)
        for tg in hl.tile(ng, block_size=bg):
            s = hl.zeros([tm, tg, lanes], dtype=torch.float32)
            for v in hl.static_range(per):
                q = torch.clamp(
                    torch.round(
                        x4[tm, tg, :, v].to(torch.float32) / scf[:, None, None]
                    ),
                    -127.0,
                    127.0,
                )
                xq[tm, tg, :, v] = q.to(torch.int8)
                s = s + q
            xs[tm, tg] = torch.sum(s, dim=-1)
        sx[tm] = sc
    return xq, sx, xs


def w4a8_i4_split(
    xq: torch.Tensor,
    xsq: torch.Tensor,
    wpt: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
    part: torch.Tensor,
) -> torch.Tensor:
    """INT8 codes ``xq`` times the operator's unsigned INT4 codes ``wpt``, with
    the zero point folded in through the group code sums ``xsq``, for each of
    ``part.size(0)`` slices of K, unscaled by the row scale. MPP pairs INT8 left
    operands with signed 4-bit codes only, so the codes go in as FP16 against
    ``uint4b_format``: every code, product and per-group sum is an integer below
    2**24, so the result is the INT32 one."""
    m, k = xq.shape
    n = wpt.size(0)
    gs = k // sc.size(0)
    splits = part.size(0)
    kps = k // splits
    for ts, tm, tn in hl.tile([splits, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(ts.begin * kps, ts.begin * kps + kps, block_size=gs):
            byte = wpt[tn, tk.index // 2].to(torch.int32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(
                xq[tm, tk].to(torch.float16),
                nib.to(torch.float16).T,
                out_dtype=torch.float32,
            )
            g = tk.begin // gs
            zp = off[g, tn].to(torch.float32)
            acc = (
                acc
                + (d.to(torch.float32) + xsq[tm, g][:, None] * zp[None, :])
                * sc[g, tn].to(torch.float32)[None, :]
            )
        part[ts.begin, tm, tn] = acc
    return part


def w4a8_split_sum_bf16(part: torch.Tensor, sx: torch.Tensor) -> torch.Tensor:
    """The sum of ``w4a8_i4_split``'s parts, scaled by the row scale, as BF16."""
    splits, m, n = part.shape
    out = torch.empty([m, n], dtype=torch.bfloat16, device=part.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for s_ in range(splits):
            acc = acc + part[s_, tm, tn]
        out[tm, tn] = (acc * sx[tm].to(torch.float32)[:, None]).to(torch.bfloat16)
    return out


def w4a8_i4_bf16(
    xq: torch.Tensor,
    sx: torch.Tensor,
    xsq: torch.Tensor,
    wpt: torch.Tensor,
    sc: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """``w4a8_i4_split`` over the whole K, scaled by the row scale, as BF16."""
    m, k = xq.shape
    n = wpt.size(0)
    gs = k // sc.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=xq.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=gs):
            byte = wpt[tn, tk.index // 2].to(torch.int32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(
                xq[tm, tk].to(torch.float16),
                nib.to(torch.float16).T,
                out_dtype=torch.float32,
            )
            g = tk.begin // gs
            zp = off[g, tn].to(torch.float32)
            acc = (
                acc
                + (d.to(torch.float32) + xsq[tm, g][:, None] * zp[None, :])
                * sc[g, tn].to(torch.float32)[None, :]
            )
        out[tm, tn] = (acc * sx[tm].to(torch.float32)[:, None]).to(torch.bfloat16)
    return out
