# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Reference math for the q4_zpf16 kernels."""

import torch

GROUP_SIZE = 256


def int8_act_quant(x):
    """Per-token symmetric INT8 of BF16 x: (codes int8 [..., K], scale fp16
    [...]). The scale is amax times fp32(1/127), one FP32 multiply, which
    equals amax / 127 in FP16 for BF16 x; the codes round the true quotient
    x / scale."""
    xf = x.float()
    inv_127 = torch.tensor(1 / 127, dtype=torch.float32, device=x.device)
    scale = (xf.abs().amax(-1, keepdim=True) * inv_127).clamp_min(2**-24).half()
    codes = torch.round(xf / scale.float()).clamp(-127, 127).to(torch.int8)
    return codes, scale.squeeze(-1)


def q4_zpf16_quantize(w, group_size=GROUP_SIZE):
    """FP32 [N, K] -> q4_zpf16 (qdata uint8 [N, K/2], scale fp16, offset fp16
    [N, K/gs]): unsigned 4-bit codes, element 2m in the low nibble of byte m.
    The scale is span / 15 as the CUDA kernels compute it, a multiply by
    fp32(1/15); the offset and codes use true divisions."""
    n, k = w.shape
    rows = w.float().reshape(n, k // group_size, group_size)
    low = rows.amin(-1, keepdim=True)
    high = rows.amax(-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    inv_15 = torch.tensor(1 / 15, dtype=torch.float32, device=w.device)
    scale = (span * inv_15).clamp_min(2**-24).half()
    offset = (low / scale.float()).half()
    codes = (
        torch.round(rows / scale.float() - offset.float())
        .clamp(0, 15)
        .to(torch.uint8)
        .reshape(n, k)
    )
    qdata = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return qdata, scale.squeeze(-1).contiguous(), offset.squeeze(-1).contiguous()


def q4_zpf16_codes(qdata):
    """uint8 [N, K/2] -> uint8 codes [N, K]."""
    return torch.stack((qdata & 15, qdata >> 4), dim=-1).reshape(qdata.shape[0], -1)


def q4_zpf16_dequantize(qdata, scale, offset):
    """FP32 [N, K] weights, (q + offset) * scale computed in FP32."""
    codes = q4_zpf16_codes(qdata).float()
    n, k = codes.shape
    groups = codes.reshape(n, scale.shape[1], -1)
    return ((groups + offset.float()[..., None]) * scale.float()[..., None]).reshape(
        n, k
    )


def random_q4_zpf16_weight(n, k, device="cuda", seed=0, group_size=GROUP_SIZE):
    """A q4_zpf16 weight quantized from random values, with a few constant groups
    (span 0) mixed in."""
    generator = torch.Generator(device).manual_seed(seed)
    w = torch.randn(n, k, device=device, generator=generator) * 0.02
    w[: max(1, n // 64), :group_size] = 0.01
    return q4_zpf16_quantize(w, group_size)
