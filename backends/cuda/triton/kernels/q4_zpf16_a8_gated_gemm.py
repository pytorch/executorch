# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 gate/up linears with a fused SiLU/mul epilogue.

The weight is a fused gate/up projection, rows ``[gate; up]`` (N = 2 * F) in
the linear kernel layout, and the output is ``silu(gate) * up``, [M, F] BF16.
Each program covers BN weight rows: BN / 2 gate rows and the BN / 2 up rows of
the same output columns, so the epilogue runs on the tile. Gate and up are
rounded to BF16 before the epilogue, exactly as the unfused linear's output
would be, and split-K partials are reduced in a fixed order before it, so every
variant matches its unfused linear followed by ``F.silu(gate) * up`` bit for
bit when both run the same split (and, for the GEMV, the same tile).
``swiglu_fp32`` instead keeps SiLU and the product in FP32 and rounds once, to
the BF16 output: ``gate * (1 / (1 + exp(-gate))) * up`` in FP32 of the BF16
gate and up, with a correctly rounded reciprocal of the FP32 denominator
(eager ``gate * torch.sigmoid(gate) * up`` on CUDA, bit for bit).

``triton::q4_zpf16_a8_gate_up_gemv`` is the dp4a decode GEMV,
``Q4_ZPF16_A8_GATE_UP`` the small-M INT8 tensor-core buckets
(``triton::q4_zpf16_a8_gate_up_m{M}``, M = 4, 8, 16, 32) and
``triton::q4_zpf16_a8_gate_up_prefill`` the INT8 tensor-core prefill GEMM.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import autotune_launch_param
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_gemv import (
    _check_operands,
    _check_split,
    _q4_zpf16_a8_gemv_rows,
    GEMV_CONFIGS,
    MAX_ROWS_PER_CTA,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_prefill_gemm import (
    _check_operands as _check_prefill_operands,
    _prefill_tile_ids,
    _prune as _prune_prefill,
    _q4_zpf16_a8_prefill_tile,
    q4_zpf16_a8_prefill_configs,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    Q4_ZPF16_K_BLOCK,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_small_m_gemm import (
    _prune,
    _q4_zpf16_a8_tile,
    _unsupported_reason as _small_m_unsupported_reason,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
    launch_dynamic_m_tiles,
    launch_split_k_gemm,
    QuantizedGemmFamily,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_tuning import (
    graph_launch_bench,
    graph_tile_bench,
    launch_tuned_kernel,
    prune_stages,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    check_split_k,
    SPLIT_K_CANDIDATES,
)
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice

# Gate/up rows the small-M buckets serve; larger M takes the prefill GEMM.
GATE_UP_BUCKETS = (4, 8, 16, 32)

# The small-M kernel's tile tables, (BLOCK_M, BLOCK_N, num_warps, stages) per
# bucket and (rows, BLOCK_M, BLOCK_N, num_warps, stages) per dynamic row range,
# retuned for gate/up tiles: the tiles within 6% of the best (CUDA graphs, cold
# L2) for a 39936 x 6656 gate/up linear at 4-32 rows.
_TILE_SPACE = {
    **dict.fromkeys((4, 8, 16), ((16, 128, 4, 3), (16, 128, 4, 2))),
    32: ((32, 128, 4, 2), (32, 64, 4, 3)),
}
_DYNAMIC_M_TILES = (
    (16, 16, 128, 4, 3),
    (32, 32, 128, 4, 2),
)


@triton.jit
def _silu_mul(gate, up, DTYPE: tl.constexpr, SWIGLU_FP32: tl.constexpr):
    """silu(gate) * up of gate and up rounded to DTYPE. In the eager op order
    silu(gate) is rounded to DTYPE before the FP32 product; with SWIGLU_FP32
    SiLU is gate times the correctly rounded reciprocal of the FP32
    denominator 1 + exp(-gate), and SiLU and the product stay FP32."""
    gate = gate.to(DTYPE).to(tl.float32)
    up = up.to(DTYPE).to(tl.float32)
    if SWIGLU_FP32:
        activated = gate * tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    else:
        activated = (gate / (1.0 + libdevice.exp(-gate))).to(DTYPE).to(tl.float32)
    return activated * up


@triton.jit
def _gate_up_rows(tile, BN: tl.constexpr, N: tl.constexpr):
    """The output columns of gate/up tile ``tile`` and its BN weight rows:
    the columns' gate rows, then their up rows."""
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    return column, (column + (lane // (BN // 2)) * (N // 2)).to(tl.int64)


@triton.jit
def _reduce_gate_up(
    P,
    AS,
    Y,
    M,
    stride_ps,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    SCALE: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sums the FP32 [SPLIT, >=M, N] gate/up partials in split order, times
    the per-token scale when SCALE, and applies the epilogue."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // (N // 2), index % (N // 2)
    mask = index < tl.cast(M, tl.int64) * (N // 2)
    gate = tl.zeros((BLOCK,), tl.float32)
    up = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        partial = P + s * stride_ps + row * N + column
        gate += tl.load(partial, mask, 0)
        up += tl.load(partial + N // 2, mask, 0)
    if SCALE:
        a_scale = tl.load(AS + row, mask, 0).to(tl.float32)
        gate = gate * a_scale
        up = up * a_scale
    tl.store(Y + index, _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32), mask)


def _reduce(partial, a_scale, out, *, scale, swiglu_fp32):
    m, n = out.shape[0], partial.shape[2]
    wrap_triton(_reduce_gate_up)[(triton.cdiv(m * (n // 2), 1024),)](
        partial,
        a_scale,
        out,
        m,
        partial.stride(0),
        n,
        partial.shape[0],
        scale,
        swiglu_fp32,
        1024,
    )


@triton.autotune(
    configs=GEMV_CONFIGS,
    key=["M", "N", "K", "SPLIT", "ROWS", "GROUP_SIZE", "SWIGLU_FP32"],
    prune_configs_by={"early_config_prune": prune_stages},
    do_bench=graph_tile_bench,
)
@triton.jit
def _q4_zpf16_a8_gate_up_gemv(
    XQ,
    AS,
    AG,
    Q,
    S,
    O,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    column, n = _gate_up_rows(tl.program_id(0), BN, N)
    row0 = tl.program_id(1).to(tl.int64) * ROWS
    split = tl.program_id(2)
    sums = _q4_zpf16_a8_gemv_rows(
        XQ, AG, Q, S, O, n, row0, split, M, N, K, SPLIT, ROWS, BK, GROUP_SIZE
    )
    output = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
    for r in tl.static_range(ROWS):
        row = row0 + r
        val = sums[r]
        if SPLIT == 1:
            val = val * tl.load(AS + row, row < M, 0).to(tl.float32)
            gate, up = tl.split(tl.reshape(val, (2, BN // 2)).trans(1, 0))
            if SWIGLU_FP32:
                gate = tl.where(row < M, gate, 1.0)
            tl.store(
                Y + row * (N // 2) + output,
                _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32),
                (output < N // 2) & (row < M),
            )
        else:
            tl.store(
                Y + split.to(tl.int64) * M * N + row * N + n,
                val,
                (column < N // 2) & (row < M),
            )


def _check_gate_up(qdata):
    if qdata.shape[0] % 2:
        raise ValueError("q4_zpf16_a8 gate/up needs an even number of weight rows")


def launch_q4_zpf16_a8_gate_up_gemv(
    codes,
    a_scale,
    group_sum,
    qdata,
    scale,
    offset,
    max_rows,
    swiglu_fp32=False,
    *,
    split_k,
):
    m, k = codes.shape
    n = qdata.shape[0]
    _check_split("q4_zpf16_a8 gate/up GEMV", split_k, k, max_rows, n)
    rows = min(MAX_ROWS_PER_CTA, triton.next_power_of_2(max(max_rows, 1)))
    out = torch.empty((m, n // 2), device=codes.device, dtype=torch.bfloat16)
    partial = (
        torch.empty((split_k, m, n), device=codes.device, dtype=torch.float32)
        if split_k > 1
        else out
    )
    launch_tuned_kernel(
        _q4_zpf16_a8_gate_up_gemv,
        lambda meta: (
            triton.cdiv(n // 2, meta["BN"] // 2),
            triton.cdiv(m, rows),
            split_k,
        ),
        (codes, a_scale, group_sum, qdata, scale, offset, partial, m, n, k, split_k),
        7,
        ROWS=rows,
        GROUP_SIZE=k // scale.shape[1],
        SWIGLU_FP32=swiglu_fp32,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        _reduce(partial, a_scale, out, scale=True, swiglu_fp32=swiglu_fp32)
    return out


_launch_gate_up_gemv = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
    do_bench=graph_launch_bench,
)(launch_q4_zpf16_a8_gate_up_gemv)


@triton_op("triton::q4_zpf16_a8_gate_up_gemv", mutates_args={})
def q4_zpf16_a8_gate_up_gemv(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    split_k: int = -1,
    swiglu_fp32: bool = False,
) -> torch.Tensor:
    """BF16 [M, N/2] = silu(gate) * up of ``triton::q4_zpf16_a8_gemv``'s product
    (same operands and constraints), for a weight with rows [gate; up]
    (N even); ``swiglu_fp32`` selects the single-rounding epilogue.
    ``split_k`` < 0 times the split-K candidates during AOTI compile."""
    if torch.version.hip is not None:
        raise RuntimeError("q4_zpf16_a8 gate/up GEMV (dp4a PTX) requires an NVIDIA GPU")
    max_rows = _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    _check_gate_up(qdata)
    args = (codes, a_scale, group_sum, qdata, scale, offset, max_rows, swiglu_fp32)
    if split_k < 0:
        return _launch_gate_up_gemv(*args)
    return launch_q4_zpf16_a8_gate_up_gemv(*args, split_k=split_k)


@q4_zpf16_a8_gate_up_gemv.register_fake
def _(codes, a_scale, group_sum, qdata, scale, offset, split_k=-1, swiglu_fp32=False):
    _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    _check_gate_up(qdata)
    return codes.new_empty((codes.shape[0], qdata.shape[0] // 2), dtype=torch.bfloat16)


@triton.jit
def _q4_zpf16_a8_gate_up_kernel(
    A,
    AS,
    AG,
    B,
    WS,
    WO,
    out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_os: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    MIN_M: tl.constexpr,
    MAX_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
):
    """``q4_zpf16_a8_small_m_gemm._q4_zpf16_a8_kernel`` over gate/up tiles:
    the epilogue into the [M, N/2] output without split-K, else
    per-token-scaled FP32 partials of all N weight rows."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)
    if M <= MIN_M or M > MAX_M or pid_m * BLOCK_M >= M:
        return
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    column, n = _gate_up_rows(pid_n, BLOCK_N, N)
    blocks: tl.constexpr = K // 256
    blocks_per_split: tl.constexpr = tl.cdiv(blocks, SPLIT_K)
    first_block = split * blocks_per_split
    last_block = tl.minimum(first_block + blocks_per_split, blocks)
    acc = _q4_zpf16_a8_tile(
        A,
        AG,
        B,
        WS,
        WO,
        m,
        n,
        first_block,
        last_block,
        M,
        N,
        K,
        GROUP_SIZE,
        BLOCK_M,
        BLOCK_N,
        PIPELINE_STAGES,
    )
    acc = acc * tl.load(AS + m, m < M, 0).to(tl.float32)[:, None]
    if SPLIT_K > 1:
        tl.store(
            out
            + split.to(tl.int64) * stride_os
            + m[:, None] * stride_om
            + n[None, :] * stride_on,
            acc,
            (m[:, None] < M) & (column[None, :] < N // 2),
        )
    else:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
        if SWIGLU_FP32:
            # Rows past M are never stored; a constant gate lets their FP32
            # epilogue fold away.
            gate = tl.where((m < M)[:, None], gate, 1.0)
        output = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out + m[:, None] * stride_om + output[None, :] * stride_on,
            _silu_mul(gate, up, out.dtype.element_ty, SWIGLU_FP32),
            (m[:, None] < M) & (output[None, :] < N // 2),
        )


_BUCKET_KERNELS = {
    bucket: triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_M": block_m, "BLOCK_N": block_n, "PIPELINE_STAGES": stages},
                num_warps=warps,
                num_stages=stages,
            )
            for block_m, block_n, warps, stages in _TILE_SPACE[bucket]
        ],
        key=["M", "N", "K", "SPLIT_K", "GROUP_SIZE", "SWIGLU_FP32"],
        prune_configs_by={"early_config_prune": _prune},
        do_bench=graph_tile_bench,
    )(_q4_zpf16_a8_gate_up_kernel)
    for bucket in GATE_UP_BUCKETS
}


def _launch_args(bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32):
    """``launch_split_k_gemm`` arguments shared by the static and dynamic
    launches: the N/2-wide output, and the gate/up reduce of the partials."""
    return {
        "bucket": bucket,
        "m": codes.shape[0],
        "n": qdata.shape[0],
        "device": codes.device,
        "block_m": min(bucket, 32),
        "inputs": (codes, a_scale, group_sum, qdata, scale, offset),
        "shape_args": (codes.shape[0], qdata.shape[0], codes.shape[1]),
        "out_n": qdata.shape[0] // 2,
        "reduce": lambda partial, out: _reduce(
            partial, a_scale, out, scale=False, swiglu_fp32=swiglu_fp32
        ),
        "GROUP_SIZE": codes.shape[1] // scale.shape[1],
        "SWIGLU_FP32": swiglu_fp32,
    }


@autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
    do_bench=graph_launch_bench,
)
def _launch_static(
    bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32, *, split_k
):
    check_split_k(split_k, codes.shape[1], Q4_ZPF16_K_BLOCK)
    return launch_split_k_gemm(
        _BUCKET_KERNELS[bucket],
        split_k=split_k,
        **_launch_args(
            bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32
        ),
        MIN_M=0,
        MAX_M=bucket,
    )


def _launch_dynamic(
    bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32
):
    return launch_dynamic_m_tiles(
        _q4_zpf16_a8_gate_up_kernel,
        _DYNAMIC_M_TILES,
        k_split_units=codes.shape[1] // Q4_ZPF16_K_BLOCK,
        **_launch_args(
            bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32
        ),
    )


def _launch(
    bucket,
    codes,
    a_scale,
    group_sum,
    qdata,
    scale,
    offset,
    swiglu_fp32=False,
    **launch_params,
):
    launch = _launch_static if isinstance(codes.shape[0], int) else _launch_dynamic
    return launch(
        bucket,
        codes,
        a_scale,
        group_sum,
        qdata,
        scale,
        offset,
        swiglu_fp32,
        **launch_params,
    )


def _prototype(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    swiglu_fp32: bool = False,
) -> torch.Tensor:
    raise NotImplementedError


def _fake(bucket, codes, a_scale, group_sum, qdata, *args):
    return codes.new_empty((codes.shape[0], qdata.shape[0] // 2), dtype=torch.bfloat16)


def _unsupported_reason(
    bucket, codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32=False
):
    reason = _small_m_unsupported_reason(
        bucket, codes, a_scale, group_sum, qdata, scale, offset
    )
    if reason is None and qdata.shape[0] % 2:
        return "gate/up needs an even number of weight rows"
    return reason


Q4_ZPF16_A8_GATE_UP = QuantizedGemmFamily(
    "q4_zpf16_a8_gate_up",
    GATE_UP_BUCKETS,
    _prototype,
    _launch,
    _fake,
    _unsupported_reason,
)


@triton.jit
def _q4_zpf16_a8_gate_up_prefill_kernel(
    A,
    AS,
    AG,
    B,
    WS,
    WO,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N // 2, BLOCK_N // 2), BLOCK_M)
    column, n = _gate_up_rows(tile, BLOCK_N, N)
    acc = _q4_zpf16_a8_prefill_tile(
        A,
        AS,
        AG,
        B,
        WS,
        WO,
        m,
        n,
        M,
        N,
        K,
        GROUP_SIZE,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        PIPELINE_STAGES,
    )
    gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
    output = tile * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    tl.store(
        Y + m[:, None] * (N // 2) + output[None, :],
        _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32),
        (m < M)[:, None] & (output < N // 2)[None, :],
    )


_q4_zpf16_a8_gate_up_prefill = triton.autotune(
    configs=q4_zpf16_a8_prefill_configs(),
    key=["M", "N", "K", "GROUP_SIZE", "SWIGLU_FP32"],
    prune_configs_by={"early_config_prune": _prune_prefill},
    do_bench=graph_tile_bench,
)(_q4_zpf16_a8_gate_up_prefill_kernel)


@triton_op("triton::q4_zpf16_a8_gate_up_prefill", mutates_args={})
def q4_zpf16_a8_gate_up_prefill(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    swiglu_fp32: bool = False,
) -> torch.Tensor:
    """BF16 [M, N/2] = silu(gate) * up of ``triton::q4_zpf16_a8_gemm_prefill``'s
    product (same operands, constraints and tuning), for a weight with rows
    [gate; up] (N even); ``swiglu_fp32`` selects the single-rounding epilogue."""
    if torch.version.hip is not None:
        raise RuntimeError(
            "q4_zpf16_a8 prefill (3xTF32 tensor-core dot) requires an NVIDIA GPU"
        )
    group_size = _check_prefill_operands(
        codes, a_scale, group_sum, qdata, scale, offset
    )
    _check_gate_up(qdata)
    m, k = codes.shape
    n = qdata.shape[0]
    out = torch.empty((m, n // 2), device=codes.device, dtype=torch.bfloat16)

    def grid(meta):
        return (
            triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n // 2, meta["BLOCK_N"] // 2),
        )

    launch_tuned_kernel(
        _q4_zpf16_a8_gate_up_prefill,
        grid,
        (codes, a_scale, group_sum, qdata, scale, offset, out, m, n, k),
        7,
        GROUP_SIZE=group_size,
        SWIGLU_FP32=swiglu_fp32,
    )
    return out


@q4_zpf16_a8_gate_up_prefill.register_fake
def _(codes, a_scale, group_sum, qdata, scale, offset, swiglu_fp32=False):
    _check_prefill_operands(codes, a_scale, group_sum, qdata, scale, offset)
    _check_gate_up(qdata)
    return codes.new_empty((codes.shape[0], qdata.shape[0] // 2), dtype=torch.bfloat16)
