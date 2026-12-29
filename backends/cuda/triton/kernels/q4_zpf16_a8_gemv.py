# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 decode GEMV (small M) with dp4a.

q4_zpf16 weights hold unsigned 4-bit codes and one fp16 scale and one fp16 offset
per group of 32, 64, 128 or 256 elements along K: w = (q + offset) * scale.
Activations arrive as per-token INT8 codes with an fp16 scale and int32
per-group code sums (the outputs of the per-token INT8 activation quantizer,
run with the weight's group size), so

    y[m, n] = a_scale[m] * sum_g scale[n, g] * (dot_g(q, a) + offset[n, g] * asum[m, g]).

The codes come in the linear kernel layout of ``pack_q4_zpf16_linear`` (within each
256-element block, byte j holds code j in its low nibble and code j + 128 in
its high nibble): masking the low and high nibbles of 32-bit qdata word w of a
block gives codes 4w..4w+3 and 128+4w..128+4w+3 as unsigned bytes, which
multiply activation words w and w + 32 of the block as they are, and dp4a
(u8 x s8) accumulates each group's dot exactly in int32: a 256-group sums both
halves of its block, a smaller group a run of words of one half. The group
epilogue runs in FP32 and the per-token scale is applied once, after the K
reduction (in the split-K reduce when K is split).
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    _size_hint,
    autotune_launch_param,
    InvalidLaunchParam,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    q4_zpf16_group_size,
    Q4_ZPF16_GROUP_SIZES,
    Q4_ZPF16_K_BLOCK,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_tuning import (
    graph_launch_bench,
    graph_tile_bench,
    launch_tuned_kernel,
    prune_stages,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    _dp4a_u8_s8,
    _max_rows,
    _split_workspace_limit,
    SPLIT_K_CANDIDATES,
)
from torch.library import triton_op, wrap_triton

MAX_ROWS_PER_CTA = 4


@triton.jit
def _row_groups(
    XQ,
    AG,
    q_lo,
    q_hi,
    scale,
    offset,
    row,
    b,
    group,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """[BN, G] FP32 sums of scale * (dot + offset * asum) over the groups of
    blocks ``b`` for one activation row. ``group`` (and ``scale`` and
    ``offset``) index the groups as [G] for groups of 256, else as [G, SUB, 2]
    by (block, run of its nibble half, nibble half)."""
    NG: tl.constexpr = K // GROUP_SIZE
    b_mask = b < K // 256
    w = row * (K // 4) + b[:, None] * 64 + tl.arange(0, 32)[None, :]
    x_lo = tl.load(XQ + w, b_mask[:, None], 0)
    x_hi = tl.load(XQ + w + 32, b_mask[:, None], 0)
    if GROUP_SIZE == 256:
        d = _dp4a_u8_s8(
            q_lo, tl.broadcast_to(x_lo[None], q_lo.shape), tl.zeros_like(q_lo)
        )
        d = _dp4a_u8_s8(q_hi, tl.broadcast_to(x_hi[None], q_hi.shape), d)
        asum = tl.load(AG + row * NG + group, b_mask, 0).to(tl.float32)
        return (tl.sum(d, 2).to(tl.float32) + offset * asum[None, :]) * scale
    else:
        BN: tl.constexpr = q_lo.shape[0]
        G: tl.constexpr = q_lo.shape[1]
        SUB: tl.constexpr = 128 // GROUP_SIZE
        zero = tl.zeros_like(q_lo)
        d_lo = _dp4a_u8_s8(q_lo, tl.broadcast_to(x_lo[None], q_lo.shape), zero)
        d_hi = _dp4a_u8_s8(q_hi, tl.broadcast_to(x_hi[None], q_hi.shape), zero)
        d = tl.join(
            tl.sum(tl.reshape(d_lo, (BN, G, SUB, 32 // SUB)), 3),
            tl.sum(tl.reshape(d_hi, (BN, G, SUB, 32 // SUB)), 3),
        )
        asum = tl.load(AG + row * NG + group, b_mask[:, None, None], 0)
        terms = (d.to(tl.float32) + offset * asum.to(tl.float32)[None]) * scale
        return tl.sum(tl.sum(terms, 3), 2)


@triton.jit
def _q4_zpf16_a8_gemv_rows(
    XQ,
    AG,
    Q,
    S,
    O,
    n,
    row0,
    split,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    ROWS: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """FP32 [BN] sums over K split ``split`` of scale * (dot + offset * asum)
    for columns ``n`` and activation rows row0..row0 + 3 (rows at or above
    ROWS or M are zero), without the per-token scale."""
    # Q: qdata viewed as int32 words [N, K/8]; XQ: int8 codes viewed as int32
    # words [M, K/4]. A 256-element block is 32 qdata words and 64 activation
    # words; K splits in blocks.
    XQ = XQ.to(tl.pointer_type(tl.int32))
    Q = Q.to(tl.pointer_type(tl.int32))
    NB: tl.constexpr = K // 256
    NG: tl.constexpr = K // GROUP_SIZE
    SUB: tl.constexpr = 128 // GROUP_SIZE
    G: tl.constexpr = BK // 256
    n_mask = n < N
    chunk: tl.constexpr = tl.cdiv(NB, G * SPLIT) * G
    acc0 = tl.zeros((n.shape[0], G), tl.float32)
    acc1 = tl.zeros((n.shape[0], G), tl.float32)
    acc2 = tl.zeros((n.shape[0], G), tl.float32)
    acc3 = tl.zeros((n.shape[0], G), tl.float32)
    for off in range(chunk // G):
        b = split * chunk + off * G + tl.arange(0, G)
        b_mask = b < NB
        w = b[:, None] * 32 + tl.arange(0, 32)[None, :]
        q = tl.load(
            Q + n[:, None, None] * (K // 8) + w[None],
            n_mask[:, None, None] & b_mask[None, :, None],
            0,
        )
        q_lo = q & 0x0F0F0F0F
        q_hi = (q >> 4) & 0x0F0F0F0F
        if GROUP_SIZE == 256:
            group = b
            meta = n[:, None] * NG + group[None, :]
            meta_mask = n_mask[:, None] & b_mask[None, :]
        else:
            # Group of (block, sub-run of its half, nibble half).
            group = (
                b[:, None, None] * (2 * SUB)
                + tl.arange(0, SUB)[None, :, None]
                + tl.arange(0, 2)[None, None, :] * SUB
            )
            meta = n[:, None, None, None] * NG + group[None]
            meta_mask = n_mask[:, None, None, None] & b_mask[None, :, None, None]
        scale = tl.load(S + meta, meta_mask, 0).to(tl.float32)
        offset = tl.load(O + meta, meta_mask, 0).to(tl.float32)
        acc0 += _row_groups(
            XQ, AG, q_lo, q_hi, scale, offset, row0, b, group, K, GROUP_SIZE
        )
        if ROWS > 1:
            if row0 + 1 < M:
                acc1 += _row_groups(
                    XQ, AG, q_lo, q_hi, scale, offset, row0 + 1, b, group, K, GROUP_SIZE
                )
        if ROWS > 2:
            if row0 + 2 < M:
                acc2 += _row_groups(
                    XQ, AG, q_lo, q_hi, scale, offset, row0 + 2, b, group, K, GROUP_SIZE
                )
            if row0 + 3 < M:
                acc3 += _row_groups(
                    XQ, AG, q_lo, q_hi, scale, offset, row0 + 3, b, group, K, GROUP_SIZE
                )
    return tl.sum(acc0, 1), tl.sum(acc1, 1), tl.sum(acc2, 1), tl.sum(acc3, 1)


GEMV_CONFIGS = [
    triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
    for bn, bk, w in [
        (4, 1024, 2),
        (8, 1024, 2),
        (8, 1024, 4),
        (16, 512, 4),
        (16, 1024, 2),
        (16, 1024, 4),
        (32, 256, 4),
        (32, 512, 2),
        (32, 512, 4),
        (32, 1024, 4),
        (32, 1024, 8),
    ]
    for st in (1, 2)
]


@triton.autotune(
    configs=GEMV_CONFIGS,
    key=["M", "N", "K", "SPLIT", "ROWS", "GROUP_SIZE"],
    prune_configs_by={"early_config_prune": prune_stages},
    do_bench=graph_tile_bench,
)
@triton.jit
def _q4_zpf16_a8_gemv(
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
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each program covers BN outputs of ROWS activation rows over one K split.
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    row0 = tl.program_id(1).to(tl.int64) * ROWS
    split = tl.program_id(2)
    sums = _q4_zpf16_a8_gemv_rows(
        XQ, AG, Q, S, O, n, row0, split, M, N, K, SPLIT, ROWS, BK, GROUP_SIZE
    )
    out = Y + split.to(tl.int64) * M * N + n
    for r in tl.static_range(ROWS):
        row = row0 + r
        val = sums[r]
        if SPLIT == 1:
            val = val * tl.load(AS + row, row < M, 0).to(tl.float32)
        tl.store(out + row * N, val, (n < N) & (row < M))


@triton.jit
def _reduce_splits(
    P, AS, Y, M, N: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.cast(M, tl.int64) * N
    mask = index < plane
    val = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        val += tl.load(P + s * plane + index, mask, 0)
    val = val * tl.load(AS + index // N, mask, 0).to(tl.float32)
    tl.store(Y + index, val, mask)


def _check_operands(codes, a_scale, group_sum, qdata, scale, offset):
    """Validates the operands and returns M's upper bound."""
    m, k = codes.shape
    n = qdata.shape[0]
    if k == 0 or k % Q4_ZPF16_K_BLOCK:
        raise ValueError(
            f"q4_zpf16_a8 GEMV needs a positive K % {Q4_ZPF16_K_BLOCK} == 0, got {k}"
        )
    group_size = q4_zpf16_group_size(k, scale.shape[1] if scale.dim() == 2 else 0)
    if group_size is None:
        raise ValueError(
            f"q4_zpf16_a8 GEMV scale {list(scale.shape)} must be [N, K/group_size] "
            f"for K = {k} and a group size of "
            f"{', '.join(map(str, Q4_ZPF16_GROUP_SIZES))}"
        )
    groups = k // group_size
    for name, t, dtype, shape in (
        ("codes", codes, torch.int8, (m, k)),
        ("a_scale", a_scale, torch.float16, (m,)),
        ("group_sum", group_sum, torch.int32, (m, groups)),
        ("qdata", qdata, torch.uint8, (n, k // 2)),
        ("scale", scale, torch.float16, (n, groups)),
        ("offset", offset, torch.float16, (n, groups)),
    ):
        if t.dtype != dtype or tuple(t.shape) != shape:
            raise ValueError(
                f"q4_zpf16_a8 GEMV {name} must be {dtype} {list(shape)}, "
                f"got {t.dtype} {list(t.shape)}"
            )
        if not t.is_contiguous():
            raise ValueError(f"q4_zpf16_a8 GEMV {name} must be contiguous")
        if t.device != codes.device:
            raise ValueError("q4_zpf16_a8 GEMV operands must be on one device")
    if codes.storage_offset() % 4 or qdata.storage_offset() % 4:
        raise ValueError("q4_zpf16_a8 GEMV codes and qdata must start on a 4-byte word")
    max_rows = _max_rows(m)
    if max_rows is None or triton.cdiv(max_rows, MAX_ROWS_PER_CTA) > 65535:
        raise ValueError("q4_zpf16_a8 GEMV needs a bounded M of at most 262140 rows")
    return max_rows


def _check_split(name, split_k, k, max_rows, n):
    """Rejects a split with no 256-element block, or whose (split_k, M, N)
    FP32 workspace at M's upper bound exceeds half the device memory."""
    if split_k not in SPLIT_K_CANDIDATES or split_k > k // Q4_ZPF16_K_BLOCK:
        raise InvalidLaunchParam(f"Illegal {name} split-K={split_k} for K={k}")
    workspace = split_k * max_rows * _size_hint(n) * 4
    if split_k > 1 and workspace > _split_workspace_limit():
        raise InvalidLaunchParam(
            f"{name} split-K={split_k} needs {workspace} workspace bytes; "
            "the autotune limit is half the device memory"
        )


def launch_q4_zpf16_a8_gemv(
    codes, a_scale, group_sum, qdata, scale, offset, max_rows, *, split_k
):
    m, k = codes.shape
    n = qdata.shape[0]
    _check_split("q4_zpf16_a8 GEMV", split_k, k, max_rows, n)
    rows = min(MAX_ROWS_PER_CTA, triton.next_power_of_2(max(max_rows, 1)))
    out = torch.empty((m, n), device=codes.device, dtype=torch.bfloat16)
    partial = (
        torch.empty((split_k, m, n), device=codes.device, dtype=torch.float32)
        if split_k > 1
        else out
    )
    launch_tuned_kernel(
        _q4_zpf16_a8_gemv,
        lambda meta: (triton.cdiv(n, meta["BN"]), triton.cdiv(m, rows), split_k),
        (codes, a_scale, group_sum, qdata, scale, offset, partial, m, n, k, split_k),
        7,
        ROWS=rows,
        GROUP_SIZE=k // scale.shape[1],
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_splits)[(triton.cdiv(m * n, 1024),)](
            partial, a_scale, out, m, n, split_k, 1024, num_warps=4
        )
    return out


_launch_q4_zpf16_a8 = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
    do_bench=graph_launch_bench,
)(launch_q4_zpf16_a8_gemv)


@triton_op("triton::q4_zpf16_a8_gemv", mutates_args={})
def q4_zpf16_a8_gemv(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    split_k: int = -1,
) -> torch.Tensor:
    """BF16 [M, N] = per-token INT8 activations (codes int8 [M, K], a_scale fp16
    [M], group_sum int32 [M, K/gs]) times q4_zpf16 weights (qdata uint8 [N, K/2]
    in the linear kernel layout of ``pack_q4_zpf16_linear``, scale and offset fp16
    [N, K/gs]), K a multiple of 256 and the group size gs = K //
    scale.shape[1] one of 32, 64, 128 or 256. For small M: rows run in CTAs
    of up to four, sized by M's upper bound, which must be at most 65535 * 4.
    ``codes`` and ``qdata`` are read as 4-byte words, so a view must start on
    one (any allocation or row slice does). NVIDIA only. ``split_k`` < 0
    times the split-K candidates during AOTI compile."""
    if torch.version.hip is not None:
        raise RuntimeError("q4_zpf16_a8 GEMV (dp4a PTX) requires an NVIDIA GPU")
    max_rows = _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    args = (codes, a_scale, group_sum, qdata, scale, offset, max_rows)
    if split_k < 0:
        return _launch_q4_zpf16_a8(*args)
    return launch_q4_zpf16_a8_gemv(*args, split_k=split_k)


@q4_zpf16_a8_gemv.register_fake
def _(codes, a_scale, group_sum, qdata, scale, offset, split_k=-1):
    _check_operands(codes, a_scale, group_sum, qdata, scale, offset)
    return codes.new_empty((codes.shape[0], qdata.shape[0]), dtype=torch.bfloat16)
