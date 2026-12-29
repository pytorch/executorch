# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Reference math for the q4_zpf16 kernels."""

import os

import torch

GROUP_SIZE = 256
# The group sizes the sweeps over every config, split or edge case run. Without
# EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1, the smallest and the largest; the op and
# routing tests run every size.
SWEPT_GROUP_SIZES = (
    (32, 64, 128, 256)
    if os.environ.get("EXECUTORCH_CUDA_EXHAUSTIVE_TESTS") == "1"
    else (32, 256)
)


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


def int8_act_qdq(x):
    codes, scale = int8_act_quant(x)
    return (codes.float() * scale.float()[..., None]).to(x.dtype)


def q4_zpf16_a8_exact(codes, a_scale, qdata, scale, offset):
    """FP32 [M, N]: a_scale[m] * sum_g scale[n, g] * (dot(q, a) + offset[n, g] * sum_g(a)),
    each group's integer dot exact."""
    m, k = codes.shape
    n, groups = scale.shape
    gs = k // groups
    a = codes.double().reshape(m, groups, gs)
    q = q4_zpf16_codes(qdata).double().reshape(n, groups, gs)
    dot = torch.einsum("mgk,ngk->mng", a, q)
    asum = a.sum(-1)[:, None, :]
    y = ((dot + offset.double()[None] * asum) * scale.double()[None]).sum(-1)
    return (y * a_scale.double()[:, None]).float()


def q4_zpf16_a8_term_sum(codes, a_scale, qdata, scale, offset):
    """FP32 [M, N]: a_scale[m] * sum_g |scale[n, g] * (dot(q, a) + offset[n, g] * sum_g(a))|,
    the scale of an FP32 accumulation of the group terms."""
    m, k = codes.shape
    n, groups = scale.shape
    a = codes.double().reshape(m, groups, -1)
    q = q4_zpf16_codes(qdata).double().reshape(n, groups, -1)
    dot = torch.einsum("mgk,ngk->mng", a, q)
    terms = (dot + offset.double()[None] * a.sum(-1)[:, None, :]) * scale.double()[None]
    return (terms.abs().sum(-1) * a_scale.double()[:, None]).float()


def q4_zpf16_a8_fake_quant_linear(x, qdata, scale, offset):
    """The fake-quant reference: BF16 W_deq, BF16 A_qdq, BF16 matmul."""
    w = q4_zpf16_dequantize(qdata, scale, offset).to(torch.bfloat16)
    return torch.nn.functional.linear(int8_act_qdq(x.to(torch.bfloat16)), w)


def shifted_activations(m, k, seed=0):
    """Activations whose mean is large next to their spread, so every group's
    offset term is large and cancels against its code dot: a positive mean
    plus small noise, a one-sided distribution, and a post-RMSNorm-like input
    with a few channels 40x larger than the rest."""
    generator = torch.Generator("cuda").manual_seed(seed)
    gain = torch.ones(k, device="cuda")
    gain[torch.randperm(k, device="cuda", generator=generator)[:8]] = 40.0
    return {
        "mean_1": torch.randn(m, k, device="cuda", generator=generator) * 0.1 + 1,
        "abs": torch.randn(m, k, device="cuda", generator=generator).abs(),
        "rms_norm": torch.randn(m, k, device="cuda", generator=generator) * gain + 0.2,
    }
