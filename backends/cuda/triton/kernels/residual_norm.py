# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""A decoder layer's post-norm, residual addition and next pre-norm in one
kernel, for BF16 streams with FP32 gains.

Inductor fuses these too, but walks each row three times, waiting for the
loads of one 1024-element block before it asks for the next. This kernel asks
for a whole row at once and reads it once. It computes what Inductor's kernels
of 1024 lanes compute, operation for operation: the sums run over the same lanes
in the same order, and no product contracts into an addition."""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
    launch_gate_up_nvfp4,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _check_static_scale,
    _check_weight,
    _has_native_e4m3,
    _has_native_fp4_conversion,
    _max_rows,
    _static_nvfp4_blocks,
    nvfp4_training_scale_convention,
)
from executorch.backends.cuda.triton.kernels.nvfp4_small_m_gemm import launch_w4a4_codes
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice

# The reduction block and warps of Inductor's 1024-lane kernels: they fix the
# order of the FP32 additions, and so the rounding of the sums.
_LANES = 1024
_WARPS = 8
# The rows of the largest decode step, and of the small-M NVFP4 bucket.
MAX_ROWS = 16


@triton.jit
def _rms_scale(squares, K: tl.constexpr, EPS: tl.constexpr):
    mean = tl.sum(squares, 1)[:, None] / tl.full([1, 1], K, tl.float32)
    return libdevice.rsqrt(mean + tl.full([1, 1], EPS, tl.float32))


@triton.jit
def _normed_row(
    U,
    R,
    UG,
    XG,
    row,
    K: tl.constexpr,
    UPDATE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    LANES: tl.constexpr,
):
    """The FP32 blocks [1, LANES] of ``y`` (BF16 values) and of ``x`` before
    its rounding, for one row."""
    lane = tl.arange(0, LANES)[None, :]
    blocks: tl.constexpr = tl.cdiv(K, LANES)
    u, r, ug, xg = (), (), (), ()
    for i in tl.static_range(blocks):
        k = i * LANES + lane
        u = u + (tl.load(U + row * K + k, k < K, 0).to(tl.float32),)
        r = r + (tl.load(R + row * K + k, k < K, 0).to(tl.float32),)
        ug = ug + (tl.load(UG + k, k < K, 0),)
        xg = xg + (tl.load(XG + k, k < K, 0),)
    squares = tl.zeros([1, LANES], tl.float32)
    for i in tl.static_range(blocks):
        squares = squares + u[i] * u[i]
    scale = _rms_scale(squares, K, UPDATE_EPS)
    y, x = (), ()
    squares = tl.zeros([1, LANES], tl.float32)
    for i in tl.static_range(blocks):
        update = (u[i] * scale * ug[i]).to(tl.bfloat16).to(tl.float32)
        y = y + ((r[i] + update).to(tl.bfloat16).to(tl.float32),)
        squares = squares + y[i] * y[i]
    scale = _rms_scale(squares, K, EPS)
    for i in tl.static_range(blocks):
        x = x + (y[i] * scale * xg[i],)
    return y, x


@triton.jit
def _residual_norm(
    U,
    R,
    UG,
    XG,
    Y,
    X,
    K: tl.constexpr,
    UPDATE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    LANES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y, x = _normed_row(U, R, UG, XG, row, K, UPDATE_EPS, EPS, LANES)
    for i in tl.static_range(tl.cdiv(K, LANES)):
        k = i * LANES + tl.arange(0, LANES)[None, :]
        tl.store(Y + row * K + k, y[i].to(tl.bfloat16), k < K)
        tl.store(X + row * K + k, x[i].to(tl.bfloat16), k < K)


@triton.jit
def _residual_norm_nvfp4(
    U,
    R,
    UG,
    XG,
    STATIC,
    Y,
    Q,
    S,
    G,
    K: tl.constexpr,
    UPDATE_EPS: tl.constexpr,
    EPS: tl.constexpr,
    LANES: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
    TRAINING: tl.constexpr,
):
    """``_residual_norm``, then ``_fused_activation`` of ``x`` with a static
    scale: every K16 block quantizes on its own."""
    row = tl.program_id(0).to(tl.int64)
    y, x = _normed_row(U, R, UG, XG, row, K, UPDATE_EPS, EPS, LANES)
    gs = tl.div_rn(1.0, tl.load(STATIC))
    for i in tl.static_range(tl.cdiv(K, LANES)):
        k = i * LANES + tl.arange(0, LANES)[None, :]
        tl.store(Y + row * K + k, y[i].to(tl.bfloat16), k < K)
        values = x[i].to(tl.bfloat16).to(tl.float32).reshape((LANES // 16, 16))
        codes, scales = _static_nvfp4_blocks(values, gs, True, NATIVE_E4M3, TRAINING)
        group = i * (LANES // 16) + tl.arange(0, LANES // 16)
        pair = group[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(Q + row * (K // 2) + pair, codes, group[:, None] < K // 16)
        tl.store(S + row * (K // 16) + group, scales, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


def _check(update, residual, *gains):
    shape, k = update.shape, update.shape[-1]
    if residual.shape != shape or any(g.shape != (k,) for g in gains):
        raise ValueError("residual norm needs equal streams [..., K] and gains [K]")
    if {update.dtype, residual.dtype} != {torch.bfloat16}:
        raise ValueError("residual norm streams must be BF16")
    if any(g.dtype != torch.float32 for g in gains):
        raise ValueError("residual norm gains must be FP32")
    if not all(t.is_contiguous() for t in (update, residual, *gains)):
        raise ValueError("residual norm inputs must be contiguous")


@triton_op("triton::residual_rms_norm", mutates_args={})
def residual_rms_norm(
    update: torch.Tensor,
    residual: torch.Tensor,
    update_gain: torch.Tensor,
    gain: torch.Tensor,
    update_eps: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(y, x)`` with ``y = residual + rms_norm(update)`` and ``x =
    rms_norm(y)`` over the last dimension. The norms run in FP32 and each
    result, the addition's included, rounds once to BF16."""
    _check(update, residual, update_gain, gain)
    k = update.shape[-1]
    y, x = torch.empty_like(residual), torch.empty_like(residual)
    wrap_triton(_residual_norm)[(update.numel() // k,)](
        update,
        residual,
        update_gain,
        gain,
        y,
        x,
        k,
        update_eps,
        eps,
        _LANES,
        num_warps=_WARPS,
        # Round each product and sum on its own, as Inductor does here.
        enable_fp_fusion=False,
    )
    return y, x


@triton_op("triton::nvfp4_residual_mlp", mutates_args={})
def nvfp4_residual_mlp(
    update: torch.Tensor,
    residual: torch.Tensor,
    update_gain: torch.Tensor,
    gain: torch.Tensor,
    update_eps: float,
    eps: float,
    gate_up_qdata: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_per_tensor_scale: torch.Tensor,
    gate_up_static_scale: torch.Tensor,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor,
    down_per_tensor_scale: torch.Tensor,
    down_static_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``residual_rms_norm`` followed by the gated NVFP4 MLP of its ``x``:
    ``(y, down(silu(gate(x)) * up(x)))``, what ``nvfp4_nvfp4_gate_up`` and the
    NVFP4 small-M GEMM compute with these static activation scales. The norm
    kernel also quantizes gate/up's input. The split-K reducer of gate/up also
    quantizes the down projection's; without a split that takes a launch of its
    own."""
    _check(update, residual, update_gain, gain)
    k = update.shape[-1]
    m = update.numel() // k
    if down_qdata.shape[1] * 4 != gate_up_qdata.shape[0]:
        raise ValueError("NVFP4 down projection must read the gate/up output")
    for weight, columns in (
        ((gate_up_qdata, gate_up_scale, gate_up_per_tensor_scale), k),
        ((down_qdata, down_scale, down_per_tensor_scale), down_qdata.shape[1] * 2),
    ):
        _check_weight(*weight)
        if weight[0].shape[1] * 2 != columns:
            raise ValueError("NVFP4 residual MLP K must match its gate/up weight")
    for static in (gate_up_static_scale, down_static_scale):
        _check_static_scale(static, update)
    if not _has_native_fp4_conversion():
        raise RuntimeError("the NVFP4 residual MLP needs native FP4")
    y = torch.empty_like(residual)
    codes = update.new_empty((m, k // 2), dtype=torch.uint8)
    scales = update.new_empty((m, k // 16), dtype=torch.uint8)
    multiplier = update.new_empty((m,), dtype=torch.float32)
    wrap_triton(_residual_norm_nvfp4)[(m,)](
        update,
        residual,
        update_gain,
        gain,
        gate_up_static_scale,
        y,
        codes,
        scales,
        multiplier,
        k,
        update_eps,
        eps,
        _LANES,
        NATIVE_E4M3=_has_native_e4m3(),
        TRAINING=nvfp4_training_scale_convention(),
        num_warps=_WARPS,
        enable_fp_fusion=False,
    )
    activation = launch_gate_up_nvfp4(
        codes,
        scales,
        multiplier,
        gate_up_qdata,
        gate_up_scale,
        gate_up_per_tensor_scale,
        down_static_scale,
        _max_rows(m),
    )
    out = launch_w4a4_codes(
        MAX_ROWS,
        *activation,
        down_qdata,
        down_scale,
        down_per_tensor_scale,
        torch.bfloat16,
    )
    return y, out
