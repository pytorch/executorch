# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Reference math for the q4_zpf16 kernels."""

import torch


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
