# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Groupwise packed INT4 linear with BF16 activations after per-token A8 QDQ.

Codes are unsigned, even K in the low nibble. FP16 scale and offset are per
output row and group of input features. Rounding each reconstructed weight
before the dot product preserves the checkpoint's operand rounding.
"""

import torch
from executorch.backends.mlx.builder.op_helpers import (
    emit_ceil_div,
    emit_floordiv,
    emit_if_else,
    emit_product,
    emit_shape,
    torch_dtype_to_scalar_type,
)
from executorch.backends.mlx.builder.op_registry import REGISTRY
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.builder.slot_manager import Slot
from executorch.backends.mlx.custom_kernel_ops import fractional_int4_shaders as shaders
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    IntOrVid,
    MetalKernelNode,
    ReshapeNode,
)
from torch import Tensor
from torch.fx import Node


def _validate(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> None:
    if x.dtype != torch.bfloat16 or codes.dtype != torch.uint8:
        raise ValueError("fractional_int4_linear requires BF16 x and uint8 codes")
    if scale.dtype != torch.float16 or offset.dtype != torch.float16:
        raise ValueError("fractional_int4_linear requires FP16 scale and offset")
    if x.ndim < 1 or codes.ndim != 2:
        raise ValueError("expected x[..., K] and codes[N, K/2]")
    n, packed_k = codes.shape
    if n < 1 or packed_k < 16 or x.shape[-1] != 2 * packed_k:
        raise ValueError("K must be positive and match the packed codes")
    if (
        scale.ndim != 2
        or scale.shape[0] != n
        or not scale.shape[1]
        or offset.shape != scale.shape
    ):
        raise ValueError("expected scale and offset with shape [N, K/G]")
    group, remainder = divmod(2 * packed_k, scale.shape[1])
    if remainder or group not in (32, 64, 128, 256):
        raise ValueError("expected group size 32, 64, 128 or 256")


@torch.library.custom_op("mlx::fractional_int4_linear", mutates_args=())
def fractional_int4_linear(
    x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    """CPU/eager reference. Only reconstruct bounded row tiles, including for lm_head."""
    _validate(x, codes, scale, offset)
    tiles = []
    for start in range(0, codes.shape[0], 128):
        rows = slice(start, start + 128)
        p = codes[rows]
        q = torch.stack((p & 15, p >> 4), dim=-1).reshape(
            p.shape[0], scale.shape[1], -1
        )
        w = (q.float() + offset[rows, :, None].float()) * scale[rows, :, None].float()
        tiles.append(torch.nn.functional.linear(x, w.flatten(1).bfloat16()))
    return torch.cat(tiles, dim=-1)


@fractional_int4_linear.register_fake
def _fake(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    _validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


@REGISTRY.register(target=[torch.ops.mlx.fractional_int4_linear.default])
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:
    x, codes, scale, offset = (arg.meta["val"] for arg in node.args)
    _validate(x, codes, scale, offset)
    n, packed_k = codes.shape
    k = 2 * packed_k
    group = k // scale.shape[1]
    if not all(isinstance(dim, int) for dim in (n, k, group)):
        raise ValueError("fractional_int4_linear requires static weight dimensions")
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    lit = IntOrVid.from_literal
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)

    def emit(name, source, header, grid_x, grid_y, threads, **extra):
        args = {"K": k, "N": n, "GS": group, **extra}
        P.emit(
            MetalKernelNode(
                name="fractional_int4_" + name,
                source=source,
                header=header,
                template_arg_names=list(args),
                template_arg_kinds=[0] * len(args),
                template_arg_values=list(args.values()),
                grid=[lit(grid_x), grid_y, lit(1)],
                threadgroup=[lit(threads), lit(1), lit(1)],
                inputs=[P.slot_to_tid(s) for s in slots],
                outputs=[P.slot_to_tid(out)],
                input_names=["x", "codes", "scales", "offsets"],
                output_names=["out"],
                output_shapes_flat=[*leading, lit(n)],
                output_shape_lengths=[len(leading) + 1],
                output_dtypes=[torch_dtype_to_scalar_type(x.dtype)],
            )
        )

    def scalar():
        # A zero-row projection has the same empty storage as its input.
        emit_if_else(
            P,
            rows,
            lambda: emit(
                "scalar", shaders.SCALAR, shaders.HEADER, 32 * n, rows, 32 * min(n, 4)
            ),
            lambda: P.emit(
                ReshapeNode(
                    x=P.slot_to_tid(slots[0]),
                    out=P.slot_to_tid(out),
                    shape=[*leading, lit(n)],
                )
            ),
        )

    def wide():
        lanes = 32 if k >= 16384 else 8
        channels = 64 // lanes
        emit(
            "wide",
            shaders.WIDE,
            shaders.HEADER,
            64 * ((n + channels - 1) // channels),
            emit_ceil_div(P, rows, 4),
            64,
            KL=lanes,
        )

    def tiled():
        emit(
            "tiled",
            shaders.TILED,
            shaders.TILE_HEADER,
            128 * ((n + 63) // 64),
            emit_ceil_div(P, rows, 64),
            128,
        )

    def small():
        emit_if_else(P, emit_floordiv(P, rows, lit(4)), wide, scalar)

    # The matrix tile consumes full 64-column blocks. Shorter group-aligned
    # tails use the SIMD kernels, which handle every multiple of 32.
    if k % 64:
        small()
    else:
        emit_if_else(P, emit_floordiv(P, rows, lit(16)), tiled, small)
    return out
