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

Linear weights are stored in one kernel layout, which ``pack_q4_zpf16_linear``
builds from that canonical one: within each 256-element block of K, whatever
the group size, byte j holds code j in its low nibble and code j + 128 in its
high nibble, so the nibbles of a run of bytes multiply two contiguous runs of
activations, and a smaller group lies within one nibble half of its block.
Every q4_zpf16_a8 linear kernel reads this layout; the embedding table keeps
the canonical one.
"""

import torch

Q4_ZPF16_GROUP_SIZES = (32, 64, 128, 256)
# K is a multiple of this block, which pack_q4_zpf16_linear interleaves and the
# linear kernels step and split K by.
Q4_ZPF16_K_BLOCK = 256


def pack_q4_zpf16_linear(qdata: torch.Tensor) -> torch.Tensor:
    """Canonical q4_zpf16 codes (uint8 [N, K/2], element 2j in the low nibble of
    byte j) -> the linear kernel layout: within each 256-element block, byte j
    holds code j (low nibble) and code j + 128 (high nibble). The layout does
    not depend on the group size."""
    if qdata.dtype != torch.uint8 or qdata.dim() != 2:
        raise ValueError("q4_zpf16 qdata must be a 2-D uint8 tensor")
    n, half_k = qdata.shape
    half = Q4_ZPF16_K_BLOCK // 2
    if half_k % half:
        raise ValueError(f"K = {half_k * 2} is not a multiple of {Q4_ZPF16_K_BLOCK}")
    codes = torch.stack((qdata & 15, qdata >> 4), -1).reshape(n, -1, Q4_ZPF16_K_BLOCK)
    return (codes[..., :half] | (codes[..., half:] << 4)).reshape(n, half_k)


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
