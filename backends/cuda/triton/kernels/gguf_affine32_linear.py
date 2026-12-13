# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decode packed GGUF Q4_1 and Q8_0 blocks to BF16 for CUDA linears.

Only top-level linear weight uses are lowered; embedding, mixed consumers,
and control-flow subgraphs are not supported by this path. Dequantization
materializes a full dense BF16 weight and is capped at 64 MiB per weight.

The block layouts follow llama.cpp's ggml-common.h (MIT, the ggml authors).
"""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.gguf_config import (
    GGUF_BLOCK_BYTES,
    GGUF_BLOCK_VALUES,
    gguf_linear_fits,
    MAX_GGUF_LINEAR_BF16_BYTES,
)
from executorch.backends.cuda.triton import routing
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from torch._ops import OpOverload
from torch.fx import Node
from torch.fx.operator_schemas import normalize_function
from torch.library import triton_op, wrap_triton


@triton.jit
def _load_f16_le(ptr, mask):
    lo = tl.load(ptr, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(ptr + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _dequantize_gguf_kernel(
    RAW,
    OUT,
    num_blocks,
    BLOCK_BYTES: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64) * BLOCKS_PER_PROGRAM + tl.arange(
        0, BLOCKS_PER_PROGRAM
    )
    lane = tl.arange(0, 32)
    valid = block < num_blocks
    src = RAW + block * BLOCK_BYTES
    d = _load_f16_le(src, valid)

    # Q4_1 stores the first 16 values in the low nibbles.
    if BLOCK_BYTES == 20:
        m = _load_f16_le(src + 2, valid)
        packed = tl.load(src[:, None] + 4 + lane[None, :] % 16, valid[:, None], 0)
        q = (packed >> (4 * (lane[None, :] // 16))) & 0xF
        values = d[:, None] * q.to(tl.float32) + m[:, None]
    else:
        packed = tl.load(src[:, None] + 2 + lane[None, :], valid[:, None], 0)
        q = packed.to(tl.int8, bitcast=True)
        values = d[:, None] * q.to(tl.float32)

    tl.store(OUT + block[:, None] * 32 + lane[None, :], values, valid[:, None])


@triton_op("triton::dequantize_gguf", mutates_args={})
def dequantize_gguf(weight: torch.Tensor, ggml_type: str) -> torch.Tensor:
    """Decode contiguous uint8 ``(..., row_bytes)`` into BF16 ``(..., K)``."""
    block_bytes = GGUF_BLOCK_BYTES[ggml_type]
    torch._check(weight.ndim >= 2 and weight.dtype == torch.uint8)
    torch._check(weight.is_contiguous() and weight.shape[-1] % block_bytes == 0)
    k = weight.shape[-1] // block_bytes * GGUF_BLOCK_VALUES
    out = weight.new_empty((*weight.shape[:-1], k), dtype=torch.bfloat16)
    num_blocks = weight.numel() // block_bytes
    if num_blocks:
        blocks_per_program = 8
        # The higher-order launch is not constant-folded by Inductor, so the
        # artifact stores the original packed weight rather than this output.
        wrap_triton(_dequantize_gguf_kernel)[
            (triton.cdiv(num_blocks, blocks_per_program),)
        ](
            weight,
            out,
            num_blocks,
            block_bytes,
            blocks_per_program,
            # Match gguf-py's separate multiply/add before BF16 rounding.
            enable_fp_fusion=False,
        )
    return out


def _op_and_args(node: Node):
    if node.op == "call_function" and isinstance(
        node.target, (EdgeOpOverload, OpOverload)
    ):
        bound = normalize_function(
            node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
        )
        if bound is not None:
            return node.target.name(), bound.kwargs
    return "", {}


def _is_linear_weight_use(weight: Node, user: Node) -> bool:
    op, args = _op_and_args(user)
    if op == "aten::linear":
        return (
            args["weight"] is weight
            and args["input"] is not weight
            and args["bias"] is not weight
        )
    if args.get("input", args.get("self")) is not weight:
        return False

    # Decomposed linear transposes its 2-D weight before feeding a GEMM RHS.
    if op in {"aten::permute", "aten::permute_copy"}:
        dims = args["dims"]
        swapped = len(dims) == 2 and dims[0] in (1, -1) and dims[1] in (0, -2)
    elif op in {"aten::transpose.int", "aten::transpose_copy.int"}:
        a, b = args["dim0"], args["dim1"]
        swapped = (a in (0, -2) and b in (1, -1)) or (b in (0, -2) and a in (1, -1))
    else:
        swapped = op in {"aten::t", "aten::t_copy"}
    if not swapped or not user.users:
        return False

    for consumer in user.users:
        gemm, inputs = _op_and_args(consumer)
        if gemm not in {"aten::mm", "aten::addmm", "aten::matmul"}:
            return False
        rhs = "other" if gemm == "aten::matmul" else "mat2"
        if inputs[rhs] is not user or any(
            arg is user for name, arg in inputs.items() if name != rhs
        ):
            return False
    return True


def plan(node: Node) -> routing.ReplacementPlan:
    kind = "gguf_dequant"
    _, args = _op_and_args(node)
    if not args:
        return routing.regular_only(kind, "cannot bind GGUF dequantization arguments")
    weight = args["weight"]
    ggml_type = args["ggml_type"]
    # Edge schemas encode ScalarType defaults as integers, unlike torch.dtype.
    output = node.meta.get("val")
    if (
        ggml_type not in GGUF_BLOCK_BYTES
        or not isinstance(output, torch.Tensor)
        or output.dtype != torch.bfloat16
    ):
        return routing.regular_only(kind, "only Q4_1 and Q8_0 BF16 are supported")
    val = weight.meta.get("val") if isinstance(weight, Node) else None
    if (
        not isinstance(val, torch.Tensor)
        or not routing.is_static(val)
        or val.ndim != 2
        or val.dtype != torch.uint8
        or not val.is_contiguous()
        or val.shape[-1] % GGUF_BLOCK_BYTES[ggml_type] != 0
        or not routing.device_supports(0, val.device)
    ):
        return routing.regular_only(
            kind, "requires contiguous static 2-D CUDA GGUF blocks"
        )
    if not node.users or not all(
        _is_linear_weight_use(node, user) for user in node.users
    ):
        return routing.regular_only(kind, "not used exclusively as a linear weight")
    if not gguf_linear_fits(*output.shape):
        return routing.regular_only(
            kind, f"dense BF16 weight exceeds {MAX_GGUF_LINEAR_BF16_BYTES >> 20} MiB"
        )
    return routing.ReplacementPlan(
        kind,
        (
            routing.Candidate(routing.REGULAR_LOWERING, "no CUDA GGUF fallback shim"),
            routing.Candidate(
                kind,
                label=f"{ggml_type} GGUF dequantization",
                kernel=torch.ops.triton.dequantize_gguf.default,
                args=(weight, ggml_type),
            ),
        ),
        kind,
        signature=f"GGUF dequantization ({ggml_type})",
    )
