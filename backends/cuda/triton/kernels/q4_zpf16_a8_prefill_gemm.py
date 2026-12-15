# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 prefill GEMM (large M) on INT8 tensor cores.

Same math and weight layout as the small-M buckets (``q4_zpf16_a8_small_m_gemm``),
with the codes centered at 8 and the sum regrouped as

    y[m, n] = a_scale[m] * (sum_g scale[n, g] * dot_g(q - 8, a)
                            + sum_g (scale * (offset + 8))[n, g] * asum[m, g]).

The unpack moves each nibble to the top of its byte and flips that byte's
top bit, which yields 16 * (q - 8) as INT8 in the same three instructions as
a plain unpack. Each group's integer dot accumulates in INT32 on tensor
cores (|16 * dot| <= group_size * 128 * 127 < 2^22), is converted exactly
(magic-number I2F) and multiplied by its scale; groups smaller than 256 lie
in one nibble half of a 256-element block and get their own tl.dots and
epilogue. The offset term does not depend on the dot, so instead of an FMA
per output and group it is a rank-K/group_size product of the activation's
group sums and ``scale * (16 * offset + 128)`` (two FP32 roundings), computed
into the initial accumulator by FP32 ``tl.dot``s of 16 groups with 3xTF32
tensor-core products: the group sums are integers below 2^15 and split
exactly, and the dropped low x low product is below 2^-22 relative. The
factor 16 folds into the per-token scale at the end.

The two sums cancel when the activation's mean is large next to its spread;
centering makes both about 15x smaller than with unsigned codes for typical
groups (|offset + 8| is about 0.5), at a cost of up to 4%. Beyond the BF16
output rounding and FP32 accumulation noise at the output column's scale, the
error then scales with the magnitudes the two sums accumulate,
a_scale * (sum_g |scale * (offset + 8) * asum| + sum_g |scale * dot_g(q - 8,
a)|): for such activations it measured up to 2.3 * 2^-24 of that at K = 6656
and 4.4 * 2^-24 at K = 19968 (it grows with the group count), and the tests
allow 2^-21 of it.

With INT32 and FP32 accumulators both live, the per-group FP32 work bounds
this kernel, so this is 1.05-1.3x faster at M = 2048 than the per-group
``(dot + offset * asum) * scale`` of the small-M kernel. Where two CTAs fit on
an SM, one CTA's group epilogue overlaps the other's MMAs.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    _check_weight,
    Q4_ZPF16_K_BLOCK,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_small_m_gemm import _column
from executorch.backends.cuda.triton.kernels.quantized_gemm_tuning import (
    graph_tile_bench,
    launch_tuned_kernel,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    prune_by_main_loop_trips,
)
from torch.library import triton_op

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, stages): BLOCK_K is the K slice of
# each block half per tl.dot, capped at the group size. From sweeps (cold L2)
# of the small-M sweep's linear shapes at M = 128..8192. A tile that needs more
# shared memory than the device has fails to launch, and the autotuner skips
# it.
_TILE_SPACE = (
    (64, 128, 128, 4, 3),
    (64, 128, 128, 4, 2),
    (64, 128, 64, 4, 3),
    (32, 128, 128, 4, 3),
    (64, 256, 128, 8, 3),
    (64, 128, 128, 8, 4),
    (64, 256, 64, 8, 3),
)


def q4_zpf16_a8_prefill_configs() -> list[triton.Config]:
    return [
        triton.Config(
            {
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "BLOCK_K": block_k,
                "PIPELINE_STAGES": stages,
            },
            num_warps=warps,
            num_stages=stages,
        )
        for block_m, block_n, block_k, warps, stages in _TILE_SPACE
    ]


def _prune(configs, named_args, **kwargs):
    # Configs that differ only in a BLOCK_K above the group size are one tile.
    group_size = int({**named_args, **kwargs}["GROUP_SIZE"])
    tiles = {}
    for config in configs:
        tile = {**config.kwargs, "BLOCK_K": min(config.kwargs["BLOCK_K"], group_size)}
        tiles.setdefault(
            (tuple(tile.items()), config.num_warps, config.num_stages), config
        )
    return prune_by_main_loop_trips(
        lambda args: int(args["K"]) // Q4_ZPF16_K_BLOCK,
        list(tiles.values()),
        named_args,
        **kwargs,
    )


@triton.jit
def _prefill_tile_ids(M, n_tiles, BLOCK_M: tl.constexpr):
    """Rows of this program's tile and the index of its column tile. Row
    blocks in groups of 8 share each weight tile while it is in L2."""
    GROUP_M: tl.constexpr = 8
    pid = tl.program_id(0)
    blocks_m = tl.cdiv(M, BLOCK_M)
    width = GROUP_M * n_tiles
    first = (pid // width) * GROUP_M
    rows = tl.minimum(blocks_m - first, GROUP_M)
    m = ((first + (pid % width) % rows) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    return m, (pid % width) // rows


@triton.jit
def _centered_nibbles(packed):
    """uint8 bytes -> (16 * (low nibble - 8), 16 * (high nibble - 8)) as INT8:
    each nibble moved to the top of its byte with its top bit flipped."""
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; shf.l.wrap.b32 t, $2, $2, 4; "
        "lop3.b32 $0, t, 0xF0F0F0F0, 0x80808080, 0x6A; "
        "lop3.b32 $1, $2, 0xF0F0F0F0, 0x80808080, 0x6A; }",
        "=r,=r,r",
        [packed],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _q4_zpf16_a8_prefill_tile(
    A,
    AS,
    AG,
    B,
    WS,
    WO,
    m,
    n,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
):
    """FP32 [BLOCK_M, BLOCK_N] for rows ``m`` and columns ``n`` over all of
    K, times the per-token scale."""
    G: tl.constexpr = K // GROUP_SIZE
    m_mask = m < M
    n_mask = n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Unrolled for the few chunks of groups of 256; a loop for smaller groups,
    # whose up to 39 chunks would multiply compile time and code size.
    if GROUP_SIZE == 256:
        for g0 in tl.static_range(0, G, 16):
            g = g0 + tl.arange(0, 16)
            asum = tl.load(
                AG + m[:, None] * G + g[None, :], m_mask[:, None] & (g < G)[None, :], 0
            )
            meta = n[None, :] * G + g[:, None]
            meta_mask = n_mask[None, :] & (g < G)[:, None]
            group_scale = tl.load(WS + meta, meta_mask, 0).to(tl.float32)
            offset = tl.load(WO + meta, meta_mask, 0).to(tl.float32)
            centered = group_scale * tl.fma(offset, 16.0, 128.0)
            acc = tl.dot(asum.to(tl.float32), centered, acc, input_precision="tf32x3")
    else:
        for g0 in tl.range(0, G, 16):
            g = g0 + tl.arange(0, 16)
            asum = tl.load(
                AG + m[:, None] * G + g[None, :], m_mask[:, None] & (g < G)[None, :], 0
            )
            meta = n[None, :] * G + g[:, None]
            meta_mask = n_mask[None, :] & (g < G)[:, None]
            group_scale = tl.load(WS + meta, meta_mask, 0).to(tl.float32)
            offset = tl.load(WO + meta, meta_mask, 0).to(tl.float32)
            centered = group_scale * tl.fma(offset, 16.0, 128.0)
            acc = tl.dot(asum.to(tl.float32), centered, acc, input_precision="tf32x3")
    if GROUP_SIZE == 256:
        for group in tl.range(0, G, num_stages=PIPELINE_STAGES):
            dot = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
            for part in tl.static_range(0, 128, BLOCK_K):
                k = group * 256 + part + tl.arange(0, BLOCK_K)
                a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
                a_hi = tl.load(
                    A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0
                )
                packed = tl.load(
                    B
                    + n[:, None] * (K // 2)
                    + (group * 128 + part + tl.arange(0, BLOCK_K))[None, :],
                    n_mask[:, None],
                    0,
                )
                lo, hi = _centered_nibbles(packed)
                dot = tl.dot(a_lo, tl.trans(lo), dot, out_dtype=tl.int32)
                dot = tl.dot(a_hi, tl.trans(hi), dot, out_dtype=tl.int32)
            scale = tl.load(WS + n * G + group, n_mask, 0).to(tl.float32)
            exact = (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
            acc += exact * scale[None, :]
    else:
        # Group sub (and sub + SUB) of block b covers its low (high) nibbles
        # [sub * GROUP_SIZE, (sub + 1) * GROUP_SIZE).
        SUB: tl.constexpr = 128 // GROUP_SIZE
        BK: tl.constexpr = BLOCK_K if BLOCK_K < GROUP_SIZE else GROUP_SIZE
        for b in tl.range(0, K // 256, num_stages=PIPELINE_STAGES):
            group = b * (2 * SUB) + tl.arange(0, 2 * SUB)
            scales = tl.load(WS + n[:, None] * G + group[None, :], n_mask[:, None], 0)
            scales = scales.to(tl.float32)
            for sub in tl.static_range(SUB):
                dot_lo = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
                dot_hi = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
                for part in tl.static_range(0, GROUP_SIZE, BK):
                    run = sub * GROUP_SIZE + part + tl.arange(0, BK)
                    k = b * 256 + run
                    a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
                    a_hi = tl.load(
                        A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0
                    )
                    packed = tl.load(
                        B + n[:, None] * (K // 2) + (b * 128 + run)[None, :],
                        n_mask[:, None],
                        0,
                    )
                    lo, hi = _centered_nibbles(packed)
                    dot_lo = tl.dot(a_lo, tl.trans(lo), dot_lo, out_dtype=tl.int32)
                    dot_hi = tl.dot(a_hi, tl.trans(hi), dot_hi, out_dtype=tl.int32)
                scale = _column(scales, sub)
                exact = (dot_lo + 0x4B400000).to(tl.float32, bitcast=True)
                acc += (exact - 12582912.0) * scale[None, :]
                scale = _column(scales, sub + SUB)
                exact = (dot_hi + 0x4B400000).to(tl.float32, bitcast=True)
                acc += (exact - 12582912.0) * scale[None, :]
    return acc * (tl.load(AS + m, m_mask, 0).to(tl.float32) * 0.0625)[:, None]


@triton.jit
def _q4_zpf16_a8_gemm_prefill_kernel(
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
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N, BLOCK_N), BLOCK_M)
    n = (tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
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
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc.to(tl.bfloat16),
        (m < M)[:, None] & (n < N)[None, :],
    )


_q4_zpf16_a8_gemm_prefill = triton.autotune(
    configs=q4_zpf16_a8_prefill_configs(),
    key=["M", "N", "K", "GROUP_SIZE"],
    prune_configs_by={"early_config_prune": _prune},
    do_bench=graph_tile_bench,
)(_q4_zpf16_a8_gemm_prefill_kernel)


def _check_operands(codes, a_scale, group_sum, qdata, scale, offset):
    """Validates the operands and returns the weight's group size."""
    group_size = _check_weight(qdata, scale, offset)
    if qdata.shape[0] == 0:
        raise ValueError("q4_zpf16_a8 prefill needs N >= 1")
    if codes.dim() != 2:
        raise ValueError(f"q4_zpf16_a8 prefill codes must be 2-D, got {codes.dim()}-D")
    m, k = codes.shape
    for name, t, dtype, shape in (
        ("codes", codes, torch.int8, (m, qdata.shape[1] * 2)),
        ("a_scale", a_scale, torch.float16, (m,)),
        ("group_sum", group_sum, torch.int32, (m, scale.shape[1])),
    ):
        if t.dtype != dtype or tuple(t.shape) != shape:
            raise ValueError(
                f"q4_zpf16_a8 prefill {name} must be {dtype} {list(shape)}, "
                f"got {t.dtype} {list(t.shape)}"
            )
        if not t.is_contiguous():
            raise ValueError(f"q4_zpf16_a8 prefill {name} must be contiguous")
        if t.device != qdata.device:
            raise ValueError("q4_zpf16_a8 prefill operands must be on one device")
    return group_size


@triton_op("triton::q4_zpf16_a8_gemm_prefill", mutates_args={})
def q4_zpf16_a8_gemm_prefill(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """BF16 [M, N] = per-token INT8 activations (codes int8 [M, K], a_scale
    fp16 [M], group_sum int32 [M, K/gs]) times q4_zpf16 weights (qdata uint8
    [N, K/2] in the linear kernel layout of ``pack_q4_zpf16_linear``, scale and
    offset fp16 [N, K/gs]), for prefill-sized M; K is a multiple of 256 and
    the group size gs = K // scale.shape[1] one of 32, 64, 128 or 256.
    Eagerly the tile is autotuned per M (tune before a CUDA-graph capture);
    traced with a dynamic M, the tile tuned at M's size hint serves every M.
    NVIDIA only.
    """
    if torch.version.hip is not None:
        raise RuntimeError(
            "q4_zpf16_a8 prefill (3xTF32 tensor-core dot) requires an NVIDIA GPU"
        )
    group_size = _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    m, k = codes.shape
    n = qdata.shape[0]
    out = torch.empty((m, n), device=codes.device, dtype=torch.bfloat16)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    launch_tuned_kernel(
        _q4_zpf16_a8_gemm_prefill,
        grid,
        (codes, a_scale, group_sum, qdata, scale, offset, out, m, n, k),
        7,
        GROUP_SIZE=group_size,
    )
    return out


@q4_zpf16_a8_gemm_prefill.register_fake
def _(codes, a_scale, group_sum, qdata, scale, offset):
    _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    return codes.new_empty((codes.shape[0], qdata.shape[0]), dtype=torch.bfloat16)
