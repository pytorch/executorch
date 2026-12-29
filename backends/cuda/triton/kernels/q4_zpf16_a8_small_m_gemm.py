# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 linears for M up to 64: one op per M bucket.

q4_zpf16 weights hold unsigned 4-bit codes q with an FP16 scale and an FP16
offset (in units of scale) per group of 32, 64, 128 or 256 values along K:
w = (q + offset) * scale. The activation arrives quantized per token: INT8
codes a, one FP16 scale per row and the INT32 sum of each row's codes over
every group. Then

    y[m, n] = a_scale[m] * sum_g scale[n, g] * (dot_g(q, a) + offset[n, g] * asum[m, g])

Each bucket op (``triton::q4_zpf16_a8_gemm_m{M}``) runs every group's integer
dot on INT8 tensor cores with INT32 accumulation and rescales it in FP32. A
group's |dot| is at most group_size * 15 * 128 <= 256 * 15 * 128 < 2^22, so
adding 0x4B400000,
reading the bits as FP32 and subtracting 1.5 * 2^23 converts it exactly
(I2F runs at a quarter of the FP32 rate). Tensor cores need 16-row
tiles: buckets up to 16 use one 16-row block, rows at or above M are masked.
The per-token scale multiplies the FP32 accumulator once, before the output (or
the split-K partial) is written; split-K partials are reduced in a fixed
order. A static M autotunes the tile per bucket and times split-K at AOTI
compile; a dynamic M runs one fixed tile per row range (``_DYNAMIC_M_TILES``)
with split-K from the SM count.

The weight codes come in the linear kernel layout of ``pack_q4_zpf16_linear``:
within each 256-element block of K, byte j holds code j in its low nibble and
code j + 128 in its high nibble. The two nibbles of a byte tile then multiply
the two contiguous halves of the block's activation, and 32-bit AND/shift
instructions extract four codes at a time. The main loop steps (and split-K
splits) K in blocks; with groups smaller than a block, each group of a block
half gets its own tile loads, tl.dot and epilogue.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import autotune_launch_param
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    q4_zpf16_group_size,
    Q4_ZPF16_GROUP_SIZES,
    Q4_ZPF16_K_BLOCK,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    launch_dynamic_m_tiles,
    launch_split_k_gemm,
    QuantizedGemmFamily,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_tuning import (
    graph_launch_bench,
    graph_tile_bench,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    check_contiguous,
    check_device,
    check_dtypes,
    check_k,
    check_rows,
    check_split_k,
    first_reason,
    prune_by_main_loop_trips,
    SPLIT_K_CANDIDATES,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true

SMALL_M_BUCKETS = (4, 8, 16, 32, 64)
# Autotune space per bucket, (BLOCK_M, BLOCK_N, num_warps, stages): tiles
# within 3-5% of the best tile and split at every swept linear (N x K of
# 8704 x 6656, 6656 x 4096, 39936 x 6656, 6656 x 19968, 202048 x 6656) for the
# bucket's row counts, from a sweep (cold L2) of 16-64 rows x 32-256
# columns x 4/8 warps x 2/3 stages x every split.
_SIXTEEN_ROW_TILES = ((16, 64, 4, 3), (16, 128, 4, 2), (16, 128, 8, 3))
_TILE_SPACE = {
    **dict.fromkeys((4, 8, 16), _SIXTEEN_ROW_TILES),
    32: ((32, 64, 4, 2), (32, 64, 4, 3), (32, 128, 4, 2)),
    64: (
        (16, 64, 4, 3),
        (32, 64, 4, 3),
        (64, 128, 4, 2),
        (64, 128, 4, 3),
        (64, 128, 8, 3),
    ),
}
# A dynamic M launches one fixed tile per row range, (rows, BLOCK_M, BLOCK_N,
# num_warps, stages), each serving M in (previous rows, rows], with the split
# launch_dynamic_m_tiles derives from the SM count: from the same sweep, the
# tiles with the lowest geometric-mean time relative to the static best.
_DYNAMIC_M_TILES = (
    (16, 16, 128, 8, 3),
    (32, 32, 64, 4, 3),
    (64, 64, 128, 4, 2),
)


@triton.jit
def _nibble_halves(packed):
    """uint8 bytes -> (low nibbles, high nibbles) as INT8."""
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; and.b32 $0, $2, 0x0F0F0F0F; shr.u32 t, $2, 4; "
        "and.b32 $1, t, 0x0F0F0F0F; }",
        "=r,=r,r",
        [packed],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _column(t, j: tl.constexpr):
    """Column j of [R, C] ``t`` (C = 2, 4 or 8), picked by splits."""
    for level in tl.static_range(3):
        if t.shape[1] > 1:
            even, odd = tl.split(tl.reshape(t, (t.shape[0], t.shape[1] // 2, 2)))
            t = odd if (j >> level) & 1 else even
    return tl.reshape(t, (t.shape[0],))


@triton.jit
def _q4_zpf16_a8_tile(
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
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
):
    """FP32 [BLOCK_M, BLOCK_N]: sum over the groups of 256-element blocks
    [first_block, last_block) of scale * (dot + offset * asum) for rows ``m``
    and columns ``n``, without the per-token scale."""
    G: tl.constexpr = K // GROUP_SIZE
    # Groups per block half.
    SUB: tl.constexpr = 128 // GROUP_SIZE
    m_mask = m < M
    n_mask = n < N
    half = tl.arange(0, 128)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(first_block, last_block, num_stages=PIPELINE_STAGES):
        if GROUP_SIZE == 256:
            k = block * 256 + half
            a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
            a_hi = tl.load(A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0)
            packed = tl.load(
                B + n[:, None] * (K // 2) + (block * 128 + half)[None, :],
                n_mask[:, None],
                0,
            )
            lo, hi = _nibble_halves(packed)
            dot = tl.dot(a_lo, tl.trans(lo), out_dtype=tl.int32)
            dot = tl.dot(a_hi, tl.trans(hi), dot, out_dtype=tl.int32)
            asum = tl.load(AG + m * G + block, m_mask, 0).to(tl.float32)
            scale = tl.load(WS + n * G + block, n_mask, 0).to(tl.float32)
            offset = tl.load(WO + n * G + block, n_mask, 0).to(tl.float32)
            exact = (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
            acc += (exact + asum[:, None] * offset[None, :]) * scale[None, :]
        else:
            # The block's group sums, scales and offsets load once, as
            # [rows, 2 * SUB] tiles; _column picks each group's.
            group = block * (2 * SUB) + tl.arange(0, 2 * SUB)
            asums = tl.load(AG + m[:, None] * G + group[None, :], m_mask[:, None], 0)
            scales = tl.load(WS + n[:, None] * G + group[None, :], n_mask[:, None], 0)
            offsets = tl.load(WO + n[:, None] * G + group[None, :], n_mask[:, None], 0)
            asums = asums.to(tl.float32)
            scales = scales.to(tl.float32)
            offsets = offsets.to(tl.float32)
            for sub in tl.static_range(SUB):
                run = sub * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
                k = block * 256 + run
                a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
                a_hi = tl.load(
                    A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0
                )
                packed = tl.load(
                    B + n[:, None] * (K // 2) + (block * 128 + run)[None, :],
                    n_mask[:, None],
                    0,
                )
                lo, hi = _nibble_halves(packed)
                for high in tl.static_range(2):
                    dot = tl.dot(
                        a_hi if high else a_lo,
                        tl.trans(hi if high else lo),
                        out_dtype=tl.int32,
                    )
                    asum = _column(asums, high * SUB + sub)
                    scale = _column(scales, high * SUB + sub)
                    offset = _column(offsets, high * SUB + sub)
                    exact = (dot + 0x4B400000).to(tl.float32, bitcast=True)
                    exact -= 12582912.0
                    acc += (exact + asum[:, None] * offset[None, :]) * scale[None, :]
    return acc


@triton.jit
def _q4_zpf16_a8_kernel(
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
):
    """Row blocks at or above M, and every block when M is outside
    (MIN_M, MAX_M], exit without reading the weight. Every other split
    writes its rows, zeros when it has no K blocks."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)
    if M <= MIN_M or M > MAX_M or pid_m * BLOCK_M >= M:
        return
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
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
    tl.store(
        out
        + split.to(tl.int64) * stride_os
        + m[:, None] * stride_om
        + n[None, :] * stride_on,
        acc if SPLIT_K > 1 else acc.to(tl.bfloat16),
        (m[:, None] < M) & (n[None, :] < N),
    )


def _prune(configs, named_args, **kwargs):
    return prune_by_main_loop_trips(
        lambda args: triton.cdiv(
            int(args["K"]) // Q4_ZPF16_K_BLOCK, int(args["SPLIT_K"])
        ),
        configs,
        named_args,
        **kwargs,
    )


def q4_zpf16_a8_autotune_configs(bucket: int) -> list[triton.Config]:
    return [
        triton.Config(
            {"BLOCK_M": block_m, "BLOCK_N": block_n, "PIPELINE_STAGES": stages},
            num_warps=warps,
            num_stages=stages,
        )
        for block_m, block_n, warps, stages in _TILE_SPACE[bucket]
    ]


_BUCKET_KERNELS = {
    bucket: triton.autotune(
        configs=q4_zpf16_a8_autotune_configs(bucket),
        key=["M", "N", "K", "SPLIT_K", "GROUP_SIZE"],
        prune_configs_by={"early_config_prune": _prune},
        do_bench=graph_tile_bench,
    )(_q4_zpf16_a8_kernel)
    for bucket in SMALL_M_BUCKETS
}


@autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
    do_bench=graph_launch_bench,
)
def _launch_static(bucket, codes, a_scale, group_sum, qdata, scale, offset, *, split_k):
    check_split_k(split_k, codes.shape[1], Q4_ZPF16_K_BLOCK)
    return launch_split_k_gemm(
        _BUCKET_KERNELS[bucket],
        bucket=bucket,
        m=codes.shape[0],
        n=qdata.shape[0],
        device=codes.device,
        split_k=split_k,
        block_m=min(bucket, 32),
        inputs=(codes, a_scale, group_sum, qdata, scale, offset),
        shape_args=(codes.shape[0], qdata.shape[0], codes.shape[1]),
        MIN_M=0,
        MAX_M=bucket,
        GROUP_SIZE=codes.shape[1] // scale.shape[1],
    )


def _launch_dynamic(bucket, codes, a_scale, group_sum, qdata, scale, offset):
    return launch_dynamic_m_tiles(
        _q4_zpf16_a8_kernel,
        _DYNAMIC_M_TILES,
        bucket=bucket,
        m=codes.shape[0],
        n=qdata.shape[0],
        k_split_units=codes.shape[1] // Q4_ZPF16_K_BLOCK,
        device=codes.device,
        block_m=min(bucket, 32),
        inputs=(codes, a_scale, group_sum, qdata, scale, offset),
        shape_args=(codes.shape[0], qdata.shape[0], codes.shape[1]),
        GROUP_SIZE=codes.shape[1] // scale.shape[1],
    )


def _launch(bucket, codes, a_scale, group_sum, qdata, scale, offset, **launch_params):
    launch = _launch_static if isinstance(codes.shape[0], int) else _launch_dynamic
    return launch(
        bucket, codes, a_scale, group_sum, qdata, scale, offset, **launch_params
    )


def _prototype(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError


def _fake(bucket, codes, a_scale, group_sum, qdata, *args):
    return codes.new_empty((codes.shape[0], qdata.shape[0]), dtype=torch.bfloat16)


def _unsupported_reason(bucket, codes, a_scale, group_sum, qdata, scale, offset):
    if torch.version.hip is not None:
        return "requires an NVIDIA GPU (PTX nibble unpack)"
    tensors = (codes, a_scale, group_sum, qdata, scale, offset)
    if a_scale.dim() != 1 or any(t.dim() != 2 for t in tensors if t is not a_scale):
        return "expects a 1-D activation scale and 2-D other tensors"
    m, k = codes.shape
    n = qdata.shape[0]
    reason = first_reason(
        check_dtypes(
            (
                ("codes", codes, (torch.int8,)),
                ("a_scale", a_scale, (torch.float16,)),
                ("group_sum", group_sum, (torch.int32,)),
                ("qdata", qdata, (torch.uint8,)),
                ("scale", scale, (torch.float16,)),
                ("offset", offset, (torch.float16,)),
            )
        ),
        check_k(k, Q4_ZPF16_K_BLOCK),
        None if not isinstance(k, int) or k > 0 else "K must be positive",
        (
            None
            if all(isinstance(d, int) for t in (qdata, scale, offset) for d in t.shape)
            else "weight shapes must be static"
        ),
        check_rows(m, bucket),
        check_contiguous(tensors),
        check_device(codes, tensors[1:]),
    )
    if reason is not None:
        return reason
    if tuple(qdata.shape) != (n, k // 2) or n < 1:
        return f"qdata must be [N, {k // 2}] for K = {k}"
    groups = scale.shape[1]
    if (
        q4_zpf16_group_size(k, groups) is None
        or tuple(scale.shape) != (n, groups)
        or tuple(offset.shape) != (n, groups)
    ):
        return (
            f"scale and offset must be [N, K/group_size] for a group size of "
            f"{', '.join(map(str, Q4_ZPF16_GROUP_SIZES))}"
        )
    if not (
        statically_known_true(a_scale.shape[0] == m)
        and statically_known_true(group_sum.shape[0] == m)
        and statically_known_true(group_sum.shape[1] == groups)
    ):
        return f"a_scale must be [M] and group_sum [M, {groups}]"
    return None


Q4_ZPF16_A8_GEMM = QuantizedGemmFamily(
    "q4_zpf16_a8_gemm",
    SMALL_M_BUCKETS,
    _prototype,
    _launch,
    _fake,
    _unsupported_reason,
)
