# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16 embedding gather, captured into AOTI through triton_op.

The table is a q4_zpf16 weight (``q4_zpf16_a8_quantized_gemm``) in its canonical
layout: uint8 codes [V, K/2] (element 2m in the low nibble of byte m), fp16
scale and offset [V, K/group_size], and row ``(q + offset) * scale`` in FP32.
"""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    _check_weight,
)
from torch._subclasses.fake_tensor import is_fake
from torch.library import triton_op, wrap_triton


@triton.jit
def _embedding(
    IDS, Q, S, OFF, Y, V, K: tl.constexpr, GROUP_SIZE: tl.constexpr, BK: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n = tl.load(IDS + t).to(tl.int64)
    # Out-of-range ids are rejected on the host in eager mode; never read
    # outside the table for them.
    valid = (n >= 0) & (n < V)
    n = tl.where(valid, n, 0)
    mask = (k < K) & valid
    q = tl.load(Q + n * (K // 2) + k // 2, mask, 0)
    code = ((q >> ((k & 1) * 4)) & 15).to(tl.float32)
    g = n * (K // GROUP_SIZE) + k // GROUP_SIZE
    scale = tl.load(S + g, mask, 0).to(tl.float32)
    offset = tl.load(OFF + g, mask, 0).to(tl.float32)
    tl.store(Y + t * K + k, (code + offset) * scale, k < K)


@triton_op("triton::q4_zpf16_embedding", mutates_args={})
def q4_zpf16_embedding(
    indices: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Rows ``indices`` of a q4_zpf16 table -> [*indices.shape, K] in
    ``output_dtype``. Eager calls outside CUDA-graph capture reject
    out-of-range ids; compiled graphs and captured calls do not validate them
    and return zero rows."""
    group_size = _check_weight(qdata, scale, offset)
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("q4_zpf16 embedding ids must be int32 or int64")
    if indices.device != qdata.device:
        raise ValueError("q4_zpf16 embedding ids and weight must be on one device")
    if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"q4_zpf16 embedding supports BF16/FP16/FP32 output, got {output_dtype}"
        )
    v, k = qdata.shape[0], qdata.shape[1] * 2
    if (
        not is_fake(indices)
        and indices.numel()
        and not torch.cuda.is_current_stream_capturing()
        and bool(((indices < 0) | (indices >= v)).any())
    ):
        raise IndexError(f"q4_zpf16 embedding index out of range for {v} rows")
    indices = indices.contiguous()
    out = torch.empty((*indices.shape, k), device=qdata.device, dtype=output_dtype)
    wrap_triton(_embedding)[(indices.numel(), triton.cdiv(k, 1024))](
        indices, qdata, scale, offset, out, v, k, group_size, 1024
    )
    return out
