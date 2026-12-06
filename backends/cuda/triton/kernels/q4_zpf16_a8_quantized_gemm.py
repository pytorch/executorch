# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""The q4_zpf16 weight format the q4_zpf16 kernels read, and its checks.

q4_zpf16 is a 4-bit weight with an FP16 zero point: unsigned 4-bit codes q in
groups of 32, 64, 128 or 256 along K, each group with an FP16 scale and an FP16
zero point (``offset``, in units of the scale, not necessarily an integer), and
``w = (q + offset) * scale`` computed in FP32. It is the weight format of the
8da4w checkpoints, unlike torchao's and XNNPACK's symmetric 8da4w weights. The
tensors are qdata uint8 [N, K/2] (element 2m in the low nibble of byte m) and
scale and offset fp16 [N, K/group_size]. K is a multiple of 256, and every op
infers the group size from the shapes, K // scale.shape[1].
"""

import torch

Q4_ZPF16_GROUP_SIZES = (32, 64, 128, 256)
# K is a multiple of this block.
Q4_ZPF16_K_BLOCK = 256


def q4_zpf16_group_size(k, groups):
    """K // groups if K is a positive multiple of 256 and that is a q4_zpf16 group
    size (32, 64, 128 or 256), else None. Symbolic sizes are specialized: the
    group size is a kernel constexpr."""
    if k <= 0 or groups <= 0 or k % Q4_ZPF16_K_BLOCK or k % groups:
        return None
    group_size = int(k // groups)
    return group_size if group_size in Q4_ZPF16_GROUP_SIZES else None


def _check_weight(qdata, scale, offset):
    """Validates a q4_zpf16 weight and returns its group size."""
    if qdata.dim() != 2 or qdata.shape[1] * 2 % Q4_ZPF16_K_BLOCK:
        raise ValueError(
            f"q4_zpf16 qdata {tuple(qdata.shape)} must be (N, K/2) with K a multiple "
            f"of {Q4_ZPF16_K_BLOCK}"
        )
    n, k = qdata.shape[0], qdata.shape[1] * 2
    group_size = q4_zpf16_group_size(k, scale.shape[1]) if scale.dim() == 2 else None
    if (
        group_size is None
        or scale.shape != (n, k // group_size)
        or offset.shape != scale.shape
    ):
        raise ValueError(
            f"q4_zpf16 scale {tuple(scale.shape)} and offset {tuple(offset.shape)} "
            f"must be (N, K/group_size) for N = {n}, K = {k} and a group size "
            f"of {', '.join(map(str, Q4_ZPF16_GROUP_SIZES))}"
        )
    if (qdata.dtype, scale.dtype, offset.dtype) != (
        torch.uint8,
        torch.float16,
        torch.float16,
    ):
        raise ValueError("q4_zpf16 qdata must be uint8, scale and offset float16")
    if not all(t.is_contiguous() for t in (qdata, scale, offset)):
        raise ValueError("q4_zpf16 weight tensors must be contiguous")
    if scale.device != qdata.device or offset.device != qdata.device:
        raise ValueError("q4_zpf16 weight tensors must be on one device")
    return group_size
