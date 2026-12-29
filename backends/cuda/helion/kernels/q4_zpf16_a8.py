# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion CuTe-backend kernels for the q4_zpf16_a8 prefill linears.

Same operands, outputs and math as ``triton::q4_zpf16_a8_gemm_prefill`` and
``triton::q4_zpf16_a8_gate_up_prefill`` (``triton/kernels/q4_zpf16_a8_prefill_gemm.py``,
``q4_zpf16_a8_gated_gemm.py``): per-token INT8 activations (codes int8 [M, K], scale
fp16 [M], per-group code sums int32 [M, K/gs]) times a q4_zpf16 weight (qdata uint8
[N, K/2] in the ``pack_q4_zpf16_linear`` layout, scale and offset fp16 [N, K/gs]),
for a group size gs of 32, 64, 128 or 256:

    y[m, n] = a_scale[m] / 16 * (sum_g (scale * (16 * offset + 128))[n, g] * asum[m, g]
                                 + sum_g scale[n, g] * dot_g(16 * (q - 8), a))

The offset term is a 3xTF32 dot over chunks of 16 groups into the initial
accumulator, and each group's code dot an INT8 ``hl.dot`` into INT32 (exact).
The gate/up kernel computes the gate rows [0, N/2) and the up rows [N/2, N) of
the same output columns and applies the same epilogue as ``_silu_mul``: gate
and up rounded to BF16, ``silu(gate)`` rounded to BF16, the product in FP32,
stored as BF16.

``make_kernel`` builds a kernel for Helion's CuTe backend at a call's sizes,
for calls whose M is static. ``make_dynamic_kernel`` builds one whose M is a
runtime size (``static_shapes=False``; every other dim and every stride
specialized), with one config per M range (``m_ranges``: ``M_RANGE_CONFIGS``,
picked on an RTX 5090, else a default), at group size 256, where Helion lowers
the kernel to its register-MMA program. The results stay within the exact-math
bounds and a BF16 rounding of the Triton ops' but are not their bits.
"""

import os

import helion
import helion.language as hl

import torch

from executorch.backends.cuda.helion import q4_zpf16_a8_swap
from executorch.backends.cuda.passes.lower_helion import DYNAMIC_MIN_SIZE

# Autotune effort for the kernels ("none": Helion's default config).
CUTE_AUTOTUNE_ENVIRONMENT_VARIABLE = "EXECUTORCH_CUDA_HELION_Q4_ZPF16_A8_CUTE_AUTOTUNE"

# The GPUs the kernels' configs were picked on: SM120 (RTX 5080 / 5090), and
# SM89 (RTX 4090), which serves small M only (``SM89_MAX_M``).
SM120 = "sm120"
SM89 = "sm89"


def target_arch() -> str | None:
    """The kernels' arch for the current CUDA device: SM120 (compute capability
    12.0), SM89 (8.9), else None."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    return {(12, 0): SM120, (8, 9): SM89}.get(torch.cuda.get_device_capability())


def _q4_zpf16_a8_prefill(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = hl.specialize(qdata.size(0))
    groups = hl.specialize(scale.size(1))
    # Fixed weight dims and layouts (static_shapes=False keeps only M a
    # runtime size: the dynamic-M kernels of ``make_dynamic_kernel``).
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(offset.size(0))
    hl.specialize(offset.size(1))
    hl.specialize(group_sum.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(a_scale.stride(0))
    hl.specialize(group_sum.stride(0))
    hl.specialize(group_sum.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    hl.specialize(offset.stride(0))
    hl.specialize(offset.stride(1))
    group_size = k // groups
    blocks = k // 256
    block_k = min(group_size, 128)
    sub_groups = max(128 // group_size, 1)
    halves = 2 if group_size < 256 else 1
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    scale_v = scale.view(n, blocks, halves, sub_groups)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered = scale[tile_n, tile_g].to(torch.float32) * (
                offset[tile_n, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc = hl.dot(asum, centered.T, acc=acc)
        for b in hl.grid(blocks):
            if group_size == 256:
                dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                for tile_j in hl.tile(128, block_size=block_k):
                    packed = qdata_v[tile_n, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                    dot = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
                group_scale = scale_v[tile_n, b, 0, 0].to(torch.float32)
                acc = acc + dot.to(torch.float32) * group_scale[None, :]
            else:
                # Group sub (sub + sub_groups) of block b covers its low (high)
                # nibbles [sub * gs, (sub + 1) * gs).
                for sub in hl.static_range(sub_groups):
                    dot_lo = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                    dot_hi = hl.zeros([tile_m, tile_n], dtype=torch.int32)
                    for tile_j in hl.tile(
                        sub * group_size, (sub + 1) * group_size, block_size=block_k
                    ):
                        packed = qdata_v[tile_n, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        dot_lo = hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot_lo)
                        dot_hi = hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot_hi)
                    scale_lo = scale_v[tile_n, b, 0, sub].to(torch.float32)
                    acc = acc + dot_lo.to(torch.float32) * scale_lo[None, :]
                    scale_hi = scale_v[tile_n, b, 1, sub].to(torch.float32)
                    acc = acc + dot_hi.to(torch.float32) * scale_hi[None, :]
        token_scale = a_scale[tile_m].to(torch.float32) * 0.0625
        out[tile_m, tile_n] = (acc * token_scale[:, None]).to(torch.bfloat16)
    return out


def _q4_zpf16_a8_gate_up_prefill(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    f = hl.specialize(qdata.size(0)) // 2
    groups = hl.specialize(scale.size(1))
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(offset.size(0))
    hl.specialize(offset.size(1))
    hl.specialize(group_sum.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(a_scale.stride(0))
    hl.specialize(group_sum.stride(0))
    hl.specialize(group_sum.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    hl.specialize(offset.stride(0))
    hl.specialize(offset.stride(1))
    group_size = k // groups
    blocks = k // 256
    block_k = min(group_size, 128)
    sub_groups = max(128 // group_size, 1)
    halves = 2 if group_size < 256 else 1
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(2, f, blocks, 128)
    scale_g = scale.view(2, f, groups)
    offset_g = offset.view(2, f, groups)
    scale_v = scale.view(2, f, blocks, halves, sub_groups)
    out = torch.empty([m, f], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_f in hl.tile([m, f]):
        acc_gate = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        acc_up = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered_gate = scale_g[0, tile_f, tile_g].to(torch.float32) * (
                offset_g[0, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            centered_up = scale_g[1, tile_f, tile_g].to(torch.float32) * (
                offset_g[1, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc_gate = hl.dot(asum, centered_gate.T, acc=acc_gate)
            acc_up = hl.dot(asum, centered_up.T, acc=acc_up)
        for b in hl.grid(blocks):
            if group_size == 256:
                dot_gate = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                dot_up = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                for tile_j in hl.tile(128, block_size=block_k):
                    a_lo = codes_v[tile_m, b, 0, tile_j]
                    a_hi = codes_v[tile_m, b, 1, tile_j]
                    packed = qdata_v[0, tile_f, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot_gate = hl.dot(a_lo, lo.T, acc=dot_gate)
                    dot_gate = hl.dot(a_hi, hi.T, acc=dot_gate)
                    packed = qdata_v[1, tile_f, b, tile_j]
                    lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                    hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                    dot_up = hl.dot(a_lo, lo.T, acc=dot_up)
                    dot_up = hl.dot(a_hi, hi.T, acc=dot_up)
                scale_gate = scale_v[0, tile_f, b, 0, 0].to(torch.float32)
                acc_gate = acc_gate + dot_gate.to(torch.float32) * scale_gate[None, :]
                scale_up = scale_v[1, tile_f, b, 0, 0].to(torch.float32)
                acc_up = acc_up + dot_up.to(torch.float32) * scale_up[None, :]
            else:
                for sub in hl.static_range(sub_groups):
                    gate_lo = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    gate_hi = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    up_lo = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    up_hi = hl.zeros([tile_m, tile_f], dtype=torch.int32)
                    for tile_j in hl.tile(
                        sub * group_size, (sub + 1) * group_size, block_size=block_k
                    ):
                        a_lo = codes_v[tile_m, b, 0, tile_j]
                        a_hi = codes_v[tile_m, b, 1, tile_j]
                        packed = qdata_v[0, tile_f, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        gate_lo = hl.dot(a_lo, lo.T, acc=gate_lo)
                        gate_hi = hl.dot(a_hi, hi.T, acc=gate_hi)
                        packed = qdata_v[1, tile_f, b, tile_j]
                        lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                        hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                        up_lo = hl.dot(a_lo, lo.T, acc=up_lo)
                        up_hi = hl.dot(a_hi, hi.T, acc=up_hi)
                    s = scale_v[0, tile_f, b, 0, sub].to(torch.float32)
                    acc_gate = acc_gate + gate_lo.to(torch.float32) * s[None, :]
                    s = scale_v[0, tile_f, b, 1, sub].to(torch.float32)
                    acc_gate = acc_gate + gate_hi.to(torch.float32) * s[None, :]
                    s = scale_v[1, tile_f, b, 0, sub].to(torch.float32)
                    acc_up = acc_up + up_lo.to(torch.float32) * s[None, :]
                    s = scale_v[1, tile_f, b, 1, sub].to(torch.float32)
                    acc_up = acc_up + up_hi.to(torch.float32) * s[None, :]
        token_scale = (a_scale[tile_m].to(torch.float32) * 0.0625)[:, None]
        gate = (acc_gate * token_scale).to(torch.bfloat16).to(torch.float32)
        up = (acc_up * token_scale).to(torch.bfloat16).to(torch.float32)
        activated = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16)
        out[tile_m, tile_f] = (activated.to(torch.float32) * up).to(torch.bfloat16)
    return out


# SM89's group-size-256 kernels: the K loop is one loop over the 256-wide
# blocks (``hl.tile(blocks, block_size=1)``) with each block's scale folded in,
# so Helion's register-MMA ring spans the blocks instead of refilling at each
# block's start behind the previous block's MMAs. The FP32 operations and their
# order are those of the kernels above (a test compares the bits).
def _q4_zpf16_a8_prefill_flat_k(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    n = hl.specialize(qdata.size(0))
    groups = hl.specialize(scale.size(1))
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(offset.size(0))
    hl.specialize(offset.size(1))
    hl.specialize(group_sum.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(a_scale.stride(0))
    hl.specialize(group_sum.stride(0))
    hl.specialize(group_sum.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    hl.specialize(offset.stride(0))
    hl.specialize(offset.stride(1))
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered = scale[tile_n, tile_g].to(torch.float32) * (
                offset[tile_n, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc = hl.dot(asum, centered.T, acc=acc)
        for tile_b in hl.tile(blocks, block_size=1):
            b = tile_b.begin
            packed = qdata_v[tile_n, b, :]
            lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
            hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
            dot = hl.zeros([tile_m, tile_n], dtype=torch.int32)
            dot = hl.dot(codes_v[tile_m, b, 0, :], lo.T, acc=dot)
            dot = hl.dot(codes_v[tile_m, b, 1, :], hi.T, acc=dot)
            group_scale = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group_scale[None, :]
        token_scale = a_scale[tile_m].to(torch.float32) * 0.0625
        out[tile_m, tile_n] = (acc * token_scale[:, None]).to(torch.bfloat16)
    return out


def _q4_zpf16_a8_gate_up_prefill_flat_k(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    m = codes.size(0)
    k = hl.specialize(codes.size(1))
    f = hl.specialize(qdata.size(0)) // 2
    groups = hl.specialize(scale.size(1))
    hl.specialize(qdata.size(1))
    hl.specialize(scale.size(0))
    hl.specialize(offset.size(0))
    hl.specialize(offset.size(1))
    hl.specialize(group_sum.size(1))
    hl.specialize(codes.stride(0))
    hl.specialize(codes.stride(1))
    hl.specialize(a_scale.stride(0))
    hl.specialize(group_sum.stride(0))
    hl.specialize(group_sum.stride(1))
    hl.specialize(qdata.stride(0))
    hl.specialize(qdata.stride(1))
    hl.specialize(scale.stride(0))
    hl.specialize(scale.stride(1))
    hl.specialize(offset.stride(0))
    hl.specialize(offset.stride(1))
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(2, f, blocks, 128)
    scale_g = scale.view(2, f, groups)
    offset_g = offset.view(2, f, groups)
    out = torch.empty([m, f], dtype=torch.bfloat16, device=codes.device)
    for tile_m, tile_f in hl.tile([m, f]):
        acc_gate = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        acc_up = hl.zeros([tile_m, tile_f], dtype=torch.float32)
        for tile_g in hl.tile(groups, block_size=16):
            asum = group_sum[tile_m, tile_g].to(torch.float32)
            centered_gate = scale_g[0, tile_f, tile_g].to(torch.float32) * (
                offset_g[0, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            centered_up = scale_g[1, tile_f, tile_g].to(torch.float32) * (
                offset_g[1, tile_f, tile_g].to(torch.float32) * 16.0 + 128.0
            )
            acc_gate = hl.dot(asum, centered_gate.T, acc=acc_gate)
            acc_up = hl.dot(asum, centered_up.T, acc=acc_up)
        for tile_b in hl.tile(blocks, block_size=1):
            b = tile_b.begin
            a_lo = codes_v[tile_m, b, 0, :]
            a_hi = codes_v[tile_m, b, 1, :]
            dot_gate = hl.zeros([tile_m, tile_f], dtype=torch.int32)
            packed = qdata_v[0, tile_f, b, :]
            lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
            hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
            dot_gate = hl.dot(a_lo, lo.T, acc=dot_gate)
            dot_gate = hl.dot(a_hi, hi.T, acc=dot_gate)
            scale_gate = scale_g[0, tile_f, b].to(torch.float32)
            acc_gate = acc_gate + dot_gate.to(torch.float32) * scale_gate[None, :]
            dot_up = hl.zeros([tile_m, tile_f], dtype=torch.int32)
            packed = qdata_v[1, tile_f, b, :]
            lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
            hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
            dot_up = hl.dot(a_lo, lo.T, acc=dot_up)
            dot_up = hl.dot(a_hi, hi.T, acc=dot_up)
            scale_up = scale_g[1, tile_f, b].to(torch.float32)
            acc_up = acc_up + dot_up.to(torch.float32) * scale_up[None, :]
        token_scale = (a_scale[tile_m].to(torch.float32) * 0.0625)[:, None]
        gate = (acc_gate * token_scale).to(torch.bfloat16).to(torch.float32)
        up = (acc_up * token_scale).to(torch.bfloat16).to(torch.float32)
        activated = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16)
        out[tile_m, tile_f] = (activated.to(torch.float32) * up).to(torch.bfloat16)
    return out


def make_kernel(gated: bool, example_args: tuple[torch.Tensor, ...]) -> helion.Kernel:
    """A new CuTe-backend object of the linear (or gate/up) kernel for the sizes
    of ``example_args`` (real tensors), with its own bindings.

    Its one config, as ``LowerHelionPass`` requires, is Helion's default config
    for those sizes or, with ``EXECUTORCH_CUDA_HELION_Q4_ZPF16_A8_CUTE_AUTOTUNE``
    set to an autotune effort ("quick", "full"), the best config Helion's
    autotuner finds on them.
    """
    fn = _q4_zpf16_a8_gate_up_prefill if gated else _q4_zpf16_a8_prefill
    effort = os.environ.get(CUTE_AUTOTUNE_ENVIRONMENT_VARIABLE, "none")
    # fast_math stays off: the epilogue's exp and division round as the Triton
    # kernel's do.
    settings = {
        "backend": "cute",
        "static_shapes": True,
        "dot_precision": "tf32x3",
        "ignore_warnings": [helion.exc.FastMathUnused],
    }
    search = helion.kernel(fn, autotune_effort=effort, **settings)
    bound = search.bind(example_args)
    if effort == "none":
        config = bound.config_spec.default_config()
    else:
        config = bound.autotune(example_args)
    return helion.kernel(fn, config=config, **settings)


def _dag(
    block_sizes: list[int],
    warps: int,
    stages: int,
    release: str = "barrier",
    unroll: int = 1,
) -> dict[str, object]:
    """A register-MMA DAG config (the rest of the config is Helion's default)."""
    return {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": warps,
        "cute_mma_dag_stages": stages,
        "cute_mma_dag_slot_release": release,
        "cute_mma_dag_unroll": unroll,
    }


def _sm89(block_sizes: list[int], warps: int, stages: int) -> dict[str, object]:
    """An SM89 config of the flat-K kernels: the register-MMA program with
    cp.async lane loads (SM89 has no TMA) and barrier slot release."""
    return {
        **_dag(block_sizes, warps, stages),
        "cute_mma_dag_loads": "lane",
    }


# The dynamic-M kernels' configs by M range: (last M of the range, config), in
# ascending order, the last range open-ended (None), by (gated, N or F, K) at
# group size 256, picked on an RTX 5090 (sm_120); other weight shapes take the
# default ranges. Up to M = 256 and from M = 1025 they are the configs of
# Helion's pretuned int4 x int8 entries (``_m_ranges_*_cuda_sm120.py``); inside
# 257-1024 they come from a finer sweep under the same keep rule.
_TILE_32x64 = _dag([32, 64], 4, 3)
_TILE_32x128 = _dag([32, 128], 4, 2)
_TILE_64x128 = _dag([64, 128], 8, 2, "mbarrier")
_TILE_128x64 = _dag([128, 64], 8, 2, "mbarrier")
_TILE_128x128 = _dag([128, 128], 8, 2, "mbarrier", 2)
M_RANGE_CONFIGS: dict[
    tuple[bool, int, int], tuple[tuple[int | None, dict[str, object]], ...]
] = {
    (False, 8704, 6656): (
        (64, _TILE_32x64),
        (128, _TILE_32x128),
        (256, _TILE_128x128),
        (448, _TILE_64x128),
        (640, _TILE_128x128),
        (768, _TILE_64x128),
        (None, _TILE_128x128),
    ),
    (False, 6656, 4096): (
        (64, _TILE_32x128),
        (256, _TILE_32x128),
        (384, _TILE_128x128),
        (448, _TILE_32x128),
        (576, _TILE_64x128),
        (768, _TILE_128x128),
        (1024, _TILE_64x128),
        (None, _TILE_128x128),
    ),
    (False, 6656, 19968): (
        (64, _TILE_32x64),
        (256, _TILE_64x128),
        (384, _TILE_128x128),
        (576, _TILE_64x128),
        (768, _TILE_128x128),
        (1024, _TILE_64x128),
        (None, _TILE_128x128),
    ),
    (False, 202048, 6656): (
        (64, _TILE_32x128),
        (256, _TILE_128x128),
        (1024, _TILE_128x128),
        (None, _TILE_128x128),
    ),
    (True, 19968, 6656): (
        (64, _TILE_32x64),
        (448, _TILE_64x128),
        (512, _TILE_128x64),
        (576, _TILE_64x128),
        (640, _TILE_128x64),
        (None, _TILE_64x128),
    ),
}
_DEFAULT_M_RANGES: dict[bool, tuple[tuple[int | None, dict[str, object]], ...]] = {
    False: (
        (64, _TILE_32x64),
        (256, _TILE_32x128),
        (None, _TILE_128x128),
    ),
    # Two accumulators: unrolled ring walks spill, and a 64x128 tile needs
    # eight warps.
    True: (
        (1024, _TILE_64x128),
        (None, _TILE_128x64),
    ),
}

# SM89: the flat-K kernels' configs by M range (as M_RANGE_CONFIGS) for the
# decoder's group-size-256 linears, picked on an RTX 4090, and the largest M at
# which the Helion kernel runs (``SM89_MAX_M``): the swap routes a call's larger
# M to its Triton op. The last range's config serves every M up to the cutoff.
# The ranges start above 64 rows: Muse Glimmer's exports run M <= 64 on their
# static forward methods (forward sizes 1-64), which decode faster than
# forward_others with these kernels; a program without them takes the first
# range's config.
# The cutoffs are where the Helion kernel stops beating what a dynamic-M export
# runs in its place: the Triton op at the one tile its compile autotunes at the
# example M (4096) for every M. From CUDA-graph timings on an RTX 4090 (medians
# of 3-5 interleaved rounds, against both tiles autotuning picks there, M every
# 1-32 rows from 5 to 640): the Helion kernel is faster at every M up to each
# cutoff (o_proj 1.03-4.7x, down 1.03-5.7x, qkv 1.03-3.3x, gate/up 1.09-1.26x)
# and slower just past it (o_proj from 225, 0.85-0.91x; down from 513,
# 0.73-0.74x; qkv from 368, 0.84-0.91x; gate/up from 129, 0.95-0.99x).
M_RANGE_CONFIGS_SM89: dict[
    tuple[bool, int, int], tuple[tuple[int | None, dict[str, object]], ...]
] = {
    (False, 8704, 6656): (
        (128, _sm89([32, 128], 8, 2)),
        (192, _sm89([64, 256], 8, 2)),
        (None, _sm89([32, 128], 8, 2)),
    ),
    (False, 6656, 4096): (
        (128, _sm89([64, 128], 4, 2)),
        (160, _sm89([32, 128], 4, 2)),
        (None, _sm89([32, 128], 4, 3)),
    ),
    (False, 6656, 19968): (
        (128, _sm89([64, 128], 8, 3)),
        (160, _sm89([64, 64], 8, 2)),
        (None, _sm89([128, 128], 8, 2)),
    ),
    (True, 19968, 6656): (
        (96, _sm89([32, 64], 4, 2)),
        (None, _sm89([64, 64], 4, 3)),
    ),
}
# The cutoffs, with the swap, which decides without Helion which calls swap.
SM89_MAX_M = q4_zpf16_a8_swap.SM89_MAX_M

# Helion specializes sizes 0 and 1, so a dynamic-M kernel serves M >= 2.
DYNAMIC_MIN_M = DYNAMIC_MIN_SIZE


def m_ranges(
    gated: bool,
    n: int,
    k: int,
    group_size: int,
    low: int = DYNAMIC_MIN_M,
    high: int | None = None,
    arch: str = SM120,
) -> tuple[tuple[int, int | None, dict[str, object]], ...] | None:
    """The dynamic-M kernel's ranges for a weight of N (gate/up: F) output
    columns over K, those meeting [low, high] (high None: unbounded): (first
    M, last M or None, config) in ascending order, neighbouring ranges of one
    config merged (each config is one compiled launch).  None where no
    dynamic-M kernel is offered: M can be below ``DYNAMIC_MIN_M``, or a group
    size below 256 (those kernels take Helion's default lowering), or on SM89
    a weight without ``M_RANGE_CONFIGS_SM89`` configs."""
    if group_size != q4_zpf16_a8_swap.DYNAMIC_GROUP_SIZE or low < DYNAMIC_MIN_M:
        return None
    if arch == SM89:
        table = M_RANGE_CONFIGS_SM89.get((gated, n, k))
        if table is None:
            return None
    else:
        table = M_RANGE_CONFIGS.get((gated, n, k), _DEFAULT_M_RANGES[gated])
    merged: list[tuple[int | None, dict[str, object]]] = []
    for last, config in table:
        if merged and merged[-1][1] == config:
            merged[-1] = (last, config)
        else:
            merged.append((last, config))
    ranges = []
    first = DYNAMIC_MIN_M
    for last, config in merged:
        if (last is None or last >= low) and (high is None or first <= high):
            ranges.append((first, last, config))
        if last is None:
            break
        first = last + 1
    return tuple(ranges)


def make_dynamic_kernel(
    gated: bool,
    n: int,
    k: int,
    group_size: int,
    low: int = DYNAMIC_MIN_M,
    high: int | None = None,
    arch: str = SM120,
) -> tuple[helion.Kernel, tuple[tuple[int, int | None], ...]] | None:
    """A new CuTe-backend object of the linear (or gate/up) kernel with M a
    runtime size (``static_shapes=False``): one config per M range of
    ``m_ranges`` (for calls with M in [low, high]), in its order, and the
    ranges, ``(first M, last M or None)``.  ``LowerHelionPass`` exports one
    launch for each config and dispatches by M
    (``helion_cute.export_cute_call``).  None where ``m_ranges`` is."""
    ranges = m_ranges(gated, n, k, group_size, low, high, arch)
    if not ranges:
        return None
    if arch == SM89:
        fn = (
            _q4_zpf16_a8_gate_up_prefill_flat_k
            if gated
            else _q4_zpf16_a8_prefill_flat_k
        )
    else:
        fn = _q4_zpf16_a8_gate_up_prefill if gated else _q4_zpf16_a8_prefill
    kernel = helion.kernel(
        fn,
        configs=[helion.Config(**config) for _first, _last, config in ranges],
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    return kernel, tuple((first, last) for first, last, _config in ranges)
