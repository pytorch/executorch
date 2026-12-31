# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 gate/up GEMM with the SiLU/mul epilogue, and that epilogue as an op
for the other gated routes: ``silu(gate) * up`` in FP32 from the FP32
projections, rounded once to the output dtype (no rounding of gate, up or
the SiLU before the product)."""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import autotune_launch_param
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _check_operands,
    _check_split,
    _check_static_scale,
    _global_scale,
    _has_native_e4m3,
    _has_native_fp4_conversion,
    _max_rows,
    _prune_w4a4,
    _quantize_activation,
    _static_nvfp4_blocks,
    _w4a4,
    nvfp4_training_scale_convention,
    SPLIT_K_CANDIDATES,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
    is_sm100,
    launch_nvfp4_kernel,
    sm100_scaled_gemm,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    autotune_do_bench,
)
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice


@triton.jit
def _silu_mul(gate, up):
    """``silu(gate) * up`` of FP32 projections, in FP32 with torch's CUDA
    SiLU formula ``gate / (1 + exp(-gate))`` (IEEE division, libdevice
    ``expf``), so storing the result rounds once: the same value as
    ``(F.silu(gate) * up).to(dtype)`` on FP32 CUDA tensors."""
    return tl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up


@triton.autotune(
    configs=_w4a4.configs,
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS"],
    prune_configs_by={"early_config_prune": _prune_w4a4},
    do_bench=autotune_do_bench,
)
@triton.jit
def _gate_up(
    A,
    AS,
    AG,
    B,
    BS,
    PTS,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    ROW_PTS: tl.constexpr,
    WEIGHT_MAJOR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N // 2, BN // 2)
    first = (pid // (GROUP_M * nn)) * GROUP_M
    gm = tl.minimum(nm - first, GROUP_M)
    m = ((first + pid % gm) * BM + tl.arange(0, BM)).to(tl.int64)
    tile = (pid % (GROUP_M * nn)) // gm
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    n = (column + (lane // (BN // 2)) * (N // 2)).to(tl.int64)
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    # For small M, put 128 weight rows on tcgen05's fixed M dimension.
    # Keep the K traversal and the split-K partial layout unchanged.
    if WEIGHT_MAJOR:
        acc = tl.zeros((BN, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for offset in range(chunk):
        block = split * chunk + offset
        k = block * (BK // 2) + kp
        s = block * (BK // 16) + sp
        a = tl.load(
            A + m[:, None] * (K // 2) + k[None, :],
            (m[:, None] < M) & (k[None, :] < K // 2),
            0,
        )
        b = tl.load(
            B + n[None, :] * (K // 2) + k[:, None],
            (column[None, :] < N // 2) & (k[:, None] < K // 2),
            0,
        )
        sa = tl.load(
            AS + m[:, None] * (K // 16) + s[None, :],
            (m[:, None] < M) & (s[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        sb = tl.load(
            BS + n[:, None] * (K // 16) + s[None, :],
            (column[:, None] < N // 2) & (s[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        if WEIGHT_MAJOR:
            acc = tl.dot_scaled(tl.trans(b), sb, "e2m1", tl.trans(a), sa, "e2m1", acc)
        else:
            acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    if WEIGHT_MAJOR:
        acc = tl.trans(acc)
    if SPLIT_K > 1:
        tl.store(
            C + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
            acc,
            (m[:, None] < M) & (column[None, :] < N // 2),
        )
    else:
        g = tl.load(AG + m, m < M, 0)
        pts = tl.load(PTS + n, column < N // 2, 0)[None, :] if ROW_PTS else tl.load(PTS)
        value = _global_scale(acc, g[:, None], pts)
        gate, up = tl.split(tl.reshape(value, (BM, 2, BN // 2)).trans(0, 2, 1))
        result = _silu_mul(gate, up)
        output_n = tile * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(
            C + m[:, None] * (N // 2) + output_n[None, :],
            result,
            (m[:, None] < M) & (output_n[None, :] < N // 2),
        )


_gate_up_sm100 = sm100_scaled_gemm(_gate_up, prefill=True)
_gate_up_sm100_small = sm100_scaled_gemm(_gate_up, weight_major=(256, 2))


def _gate_up_kernel(max_rows, k, split_k):
    """The tuner for a declared row bound: a tuned pick is looked up by the
    example M alone, which a dynamic export can share with a decode step."""
    if not is_sm100():
        return _gate_up
    # Whole K256 tiles keep the split boundaries of the K128 tiles.
    if max_rows is not None and max_rows <= 16 and k % (256 * split_k) == 0:
        return _gate_up_sm100_small
    return _gate_up_sm100


@triton.jit
def _reduced_gate_up(
    P,
    G,
    PTS,
    M,
    row,
    column,
    mask,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROW_PTS: tl.constexpr,
):
    split = tl.arange(0, SPLIT_K)
    offset = split[:, None].to(tl.int64) * M * N + row[None, :] * N + column[None, :]
    gate = tl.sum(tl.load(P + offset, mask[None, :], 0), 0)
    up = tl.sum(tl.load(P + offset + N // 2, mask[None, :], 0), 0)
    g = tl.load(G + row, mask, 0)
    gate_pts = tl.load(PTS + column, mask, 0) if ROW_PTS else tl.load(PTS)
    up_pts = tl.load(PTS + column + N // 2, mask, 0) if ROW_PTS else gate_pts
    return _silu_mul(_global_scale(gate, g, gate_pts), _global_scale(up, g, up_pts))


@triton.jit
def _reduce_gate_up(
    P,
    G,
    PTS,
    Y,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_PTS: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // (N // 2), index % (N // 2)
    mask = index < tl.cast(M, tl.int64) * (N // 2)
    result = _reduced_gate_up(P, G, PTS, M, row, column, mask, N, SPLIT_K, ROW_PTS)
    tl.store(Y + index, result, mask)


@triton.jit
def _reduce_gate_up_nvfp4(
    P,
    G,
    PTS,
    STATIC,
    Q,
    S,
    QG,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_PTS: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
    TRAINING: tl.constexpr,
):
    """``_reduce_gate_up`` in BF16, then ``_fused_activation`` of its output
    with a static scale: every K16 block quantizes on its own."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // (N // 2), index % (N // 2)
    mask = index < tl.cast(M, tl.int64) * (N // 2)
    result = _reduced_gate_up(P, G, PTS, M, row, column, mask, N, SPLIT_K, ROW_PTS)
    x = result.to(tl.bfloat16).to(tl.float32).reshape((BLOCK // 16, 16))
    gs = tl.div_rn(1.0, tl.load(STATIC))
    codes, scales = _static_nvfp4_blocks(x, gs, True, NATIVE_E4M3, TRAINING)
    group = tl.program_id(0).to(tl.int64) * (BLOCK // 16) + tl.arange(0, BLOCK // 16)
    valid = group < tl.cast(M, tl.int64) * (N // 32)
    pair = group[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(Q + pair, codes, valid[:, None])
    tl.store(S + group, scales, valid)
    tl.store(QG + row, tl.div_rn(1.0, gs), mask & (column == 0))


def _launch_w4a4_gate_up_impl(
    x, qdata, scale, pts, static_scale, max_rows, *, split_k, output_dtype=None
):
    m, k = x.shape
    n = qdata.shape[0]
    if n % 2:
        raise ValueError("NVFP4 gate/up requires an even output dimension")
    _check_split(k, split_k, m=max_rows, n=n)
    a, sa, g = _quantize_activation(x, static_scale)
    out = torch.empty((m, n // 2), device=x.device, dtype=output_dtype or x.dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )
    _launch_gate_up(a, sa, g, qdata, scale, pts, partial, max_rows, split_k)
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_gate_up)[(triton.cdiv(m * (n // 2), 256),)](
            partial, g, pts, out, m, n, split_k, 256, ROW_PTS=pts.numel() != 1
        )
    return out


def _launch_gate_up(a, sa, g, qdata, scale, pts, partial, max_rows, split_k):
    m, n, k = a.shape[0], qdata.shape[0], qdata.shape[1] * 2

    def grid(meta):
        return (
            triton.cdiv(m, meta["BM"]) * triton.cdiv(n // 2, meta["BN"] // 2),
            split_k,
        )

    kernel = _gate_up_kernel(max_rows, k, split_k)
    # PyTorch analyzes a kernel only with every argument passed; the SM100 tiles
    # carry WEIGHT_MAJOR themselves.
    flags = {"WEIGHT_MAJOR": False} if kernel is _gate_up else {}
    launch_nvfp4_kernel(
        kernel,
        grid,
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split_k),
        7,
        ROW_PTS=pts.numel() != 1,
        **flags,
    )


_launch_w4a4_gate_up = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a4_gate_up_impl)


def _launch_gate_up_nvfp4_impl(
    a, sa, g, qdata, scale, pts, static_scale, max_rows, *, split_k
):
    """The gate/up projection of NVFP4 activations ``(a, sa, g)``, its BF16
    output quantized with ``static_scale`` for the next projection."""
    m, n = a.shape[0], qdata.shape[0]
    _check_split(qdata.shape[1] * 2, split_k, m=max_rows, n=n)
    if split_k == 1:
        out = torch.empty((m, n // 2), device=a.device, dtype=torch.bfloat16)
        _launch_gate_up(a, sa, g, qdata, scale, pts, out, max_rows, split_k)
        return _quantize_activation(out, static_scale)
    partial = torch.empty((split_k, m, n), device=a.device, dtype=torch.float32)
    _launch_gate_up(a, sa, g, qdata, scale, pts, partial, max_rows, split_k)
    codes = torch.empty((m, n // 4), device=a.device, dtype=torch.uint8)
    scales = torch.empty((m, n // 32), device=a.device, dtype=torch.uint8)
    multiplier = torch.empty((m,), device=a.device, dtype=torch.float32)
    if not _QUEUING_ONLY.get():
        wrap_triton(_reduce_gate_up_nvfp4)[(triton.cdiv(m * (n // 2), 256),)](
            partial,
            g,
            pts,
            static_scale,
            codes,
            scales,
            multiplier,
            m,
            n,
            split_k,
            256,
            ROW_PTS=pts.numel() != 1,
            NATIVE_E4M3=_has_native_e4m3(),
            TRAINING=nvfp4_training_scale_convention(),
        )
    return codes, scales, multiplier


launch_gate_up_nvfp4 = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_gate_up_nvfp4_impl)


@triton_op("triton::nvfp4_nvfp4_gate_up", mutates_args={})
def nvfp4_nvfp4_gate_up(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    static_scale: torch.Tensor | None = None,
    split_k: int = -1,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused NVFP4-activation gate/up GEMM with the SiLU-gating epilogue.
    Native FP4 only: elsewhere the dispatch runs the linear route followed by
    SiLU-gating. It takes no ``global_scale``: like ``nvfp4_nvfp4_gemm`` and
    ``nvfp4_nvfp4_decode`` on native FP4, it keeps ``e2m1 * e4m3`` exact and
    applies ``per_tensor_scale`` in the FP32 epilogue, and a weight's
    ``global_scale`` only changes the routes that decode weights to 16 bits."""
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_static_scale(static_scale, x)
    if not _has_native_fp4_conversion():
        raise RuntimeError(
            "The fused NVFP4 gate/up GEMM requires an SM100, SM103 or SM120+ CUDA target"
        )
    launch = _launch_w4a4_gate_up if split_k < 0 else _launch_w4a4_gate_up_impl
    kwargs = {} if split_k < 0 else {"split_k": split_k}
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    return launch(
        x,
        qdata,
        scale,
        per_tensor_scale,
        static_scale,
        _max_rows(x.shape[0]),
        **kwargs,
    )


@triton.jit
def _silu_mul_kernel(P, Y, total, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < total
    row, column = index // (N // 2), index % (N // 2)
    gate = tl.load(P + row * N + column, mask, 0).to(tl.float32)
    up = tl.load(P + row * N + column + N // 2, mask, 0).to(tl.float32)
    tl.store(Y + index, _silu_mul(gate, up), mask)


@triton_op("triton::nvfp4_silu_mul", mutates_args={})
def nvfp4_silu_mul(projected: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    """``[M, N]`` FP32 ``[gate | up]`` projections -> ``[M, N / 2]``
    ``silu(gate) * up`` in ``output_dtype``, computed in FP32 and rounded once
    (``_silu_mul``, the fused gate/up GEMM's epilogue)."""
    if projected.dim() != 2 or projected.shape[1] % 2 or not projected.is_contiguous():
        raise ValueError("NVFP4 SiLU-gating takes contiguous [M, N] with even N")
    if projected.dtype != torch.float32:
        raise ValueError("NVFP4 SiLU-gating takes the FP32 projections")
    m, n = projected.shape
    out = torch.empty((m, n // 2), device=projected.device, dtype=output_dtype)
    total = m * (n // 2)
    wrap_triton(_silu_mul_kernel)[(triton.cdiv(total, 1024),)](
        projected, out, total, n, 1024
    )
    return out
