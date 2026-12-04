# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Packed INT4 linear with a least-squares reconstruction scale per A8 group."""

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
from executorch.backends.mlx.custom_kernel_ops import (
    group_scale_linear_shaders as shaders,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    IntOrVid,
    MetalKernelNode,
    ReshapeNode,
)
from torch import nn, Tensor
from torch.fx import Node


GROUP_SIZE = 256


def _fit_weights(codes, scale, offset):
    """Fit BF16((q + offset) * scale) to slope * (q - 8) + intercept.

    Only 16 reconstructed weights exist per group. Weight their moments by
    the observed nibble counts. Bound temporary storage independently of N.
    """
    n, groups = scale.shape
    slope = scale.new_empty((groups, n), dtype=torch.float32)
    intercept = torch.empty_like(slope)
    if codes.is_meta:
        return slope, intercept
    levels = torch.arange(16, dtype=torch.float32, device=codes.device)
    signed = levels.double() - 8
    for start in range(0, n, 128):
        rows = slice(start, start + 128)
        packed = codes[rows].reshape(-1, groups, GROUP_SIZE // 2)
        counts = codes.new_zeros((*packed.shape[:2], 16), dtype=torch.int32)
        ones = torch.ones_like(packed, dtype=torch.int32)
        counts.scatter_add_(-1, (packed & 15).long(), ones)
        counts.scatter_add_(-1, (packed >> 4).long(), ones)
        target = (
            ((levels + offset[rows, :, None].float()) * scale[rows, :, None].float())
            .bfloat16()
            .double()
        )
        freq = counts.double() / GROUP_SIZE
        mean_c = (freq * signed).sum(-1, keepdim=True)
        mean_w = (freq * target).sum(-1, keepdim=True)
        centered = signed - mean_c
        var = (freq * centered.square()).sum(-1)
        cov = (freq * centered * (target - mean_w)).sum(-1)
        # A constant group is represented exactly by its intercept.
        b = torch.where(var > 0, cov / var.clamp_min(1e-20), 0.0)
        slope[:, rows] = b.T
        intercept[:, rows] = (mean_w.squeeze(-1) - b * mean_c.squeeze(-1)).T
    return slope, intercept


class GroupScaleLinear(nn.Module):
    @classmethod
    def from_weight(cls, weight):
        if (
            weight.group_size != GROUP_SIZE
            or weight.shape[1] <= GROUP_SIZE
            or weight.shape[0] < 8
        ):
            return None
        return cls(weight)

    def __init__(self, weight):
        super().__init__()
        codes = weight.codes.detach()
        slope, intercept = _fit_weights(
            codes, weight.scale.detach(), weight.offset.detach()
        )
        # Flipping each nibble's sign bit converts unsigned q to signed q-8.
        self.register_buffer("codes", codes ^ 0x88)
        self.register_buffer("slope", slope)
        self.register_buffer("intercept", intercept)

    def forward(self, x):
        return group_scale_linear(x.bfloat16(), self.codes, self.slope, self.intercept)


def _validate(x, codes, slope, intercept):
    if (
        x.dtype != torch.bfloat16
        or codes.dtype != torch.uint8
        or x.ndim < 1
        or codes.ndim != 2
    ):
        raise ValueError("expected BF16 x[..., K] and uint8 packed codes[N, K/2]")
    n, packed_k = codes.shape
    k = x.shape[-1]
    if k != 2 * packed_k or k % GROUP_SIZE or k <= GROUP_SIZE or n < 8:
        raise ValueError(
            "expected multiple 256-element groups, matching K, and at least 8 channels"
        )
    if (
        slope.dtype != torch.float32
        or intercept.dtype != slope.dtype
        or slope.shape != (k // GROUP_SIZE, n)
        or intercept.shape != slope.shape
    ):
        raise ValueError("expected FP32 slope and intercept with shape [K/256, N]")


@torch.library.custom_op("mlx::group_scale_linear", mutates_args=())
def group_scale_linear(
    x: Tensor, codes: Tensor, slope: Tensor, intercept: Tensor
) -> Tensor:
    _validate(x, codes, slope, intercept)
    k = x.shape[-1]
    groups = k // GROUP_SIZE
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    a = (xf / scale).round().clamp(-127, 127)
    r = a * scale
    a = a.reshape(-1, groups, GROUP_SIZE)
    error = (r.bfloat16().float() - r).reshape_as(a)
    gain = scale.reshape(-1, 1) + (a * error).sum(-1) / a.square().sum(-1).clamp_min(1)
    outputs = []
    for start in range(0, codes.shape[0], 128):
        rows = slice(start, start + 128)
        p = codes[rows] ^ 0x88
        c = (
            torch.stack((p & 15, p >> 4), dim=-1)
            .reshape(-1, groups, GROUP_SIZE)
            .float()
            - 8
        )
        dot = torch.einsum("mgk,ngk->mgn", a, c)
        y = gain.unsqueeze(-1) * (
            dot * slope[:, rows] + a.sum(-1, keepdim=True) * intercept[:, rows]
        )
        outputs.append(y.sum(1).bfloat16())
    return torch.cat(outputs, dim=-1).reshape(*x.shape[:-1], codes.shape[0])


@group_scale_linear.register_fake
def _fake(x, codes, slope, intercept):
    _validate(x, codes, slope, intercept)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


@REGISTRY.register(target=[torch.ops.mlx.group_scale_linear.default])
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:
    x, codes, slope, intercept = (arg.meta["val"] for arg in node.args)
    _validate(x, codes, slope, intercept)
    x_slot, code_slot, slope_slot, intercept_slot = P.args(node)
    out = P.make_or_get_slot(node)
    lit = IntOrVid.from_literal
    leading = emit_shape(P, node.args[0], x_slot, end_dim=-1)
    rows = emit_product(P, leading)
    n, k = codes.shape[0], x.shape[-1]
    groups = k // GROUP_SIZE
    shape = [*leading, lit(n)]
    _, a_slot = P.make_tmp_slot()
    _, gains_slot = P.make_tmp_slot()

    def emit(name, source, header, inputs, outputs, grid, threads):
        P.emit(
            MetalKernelNode(
                name="group_scale_linear_" + name,
                source=source,
                header=header,
                template_arg_names=["K", "N", "G"],
                template_arg_kinds=[0, 0, 0],
                template_arg_values=[k, n, groups],
                grid=[*grid, lit(1)],
                threadgroup=[lit(threads), lit(1), lit(1)],
                inputs=[P.slot_to_tid(s) for s in inputs.values()],
                input_names=list(inputs),
                outputs=[P.slot_to_tid(s) for s, _, _ in outputs.values()],
                output_names=list(outputs),
                output_shapes_flat=[
                    dim for _, _, dims in outputs.values() for dim in dims
                ],
                output_shape_lengths=[len(dims) for _, _, dims in outputs.values()],
                output_dtypes=[
                    torch_dtype_to_scalar_type(dtype)
                    for _, dtype, _ in outputs.values()
                ],
            )
        )

    def dotted(tiled):
        # MPP consumes full activation tiles. Padding also makes its last
        # group-scale load valid when dynamic M ends partway through a tile.
        blocks = emit_ceil_div(P, rows, 32) if tiled else rows
        padded = emit_product(P, [blocks, lit(32)]) if tiled else rows
        emit(
            "quantize",
            shaders.QUANTIZE,
            shaders.HEADER,
            {"x": x_slot},
            {
                "a": (a_slot, torch.int8, [padded, lit(k)]),
                "params": (gains_slot, torch.float32, [padded, lit(2), lit(groups)]),
            },
            [lit(256), padded],
            256,
        )
        emit(
            "matrix" if tiled else "vector",
            shaders.MATRIX if tiled else shaders.VECTOR,
            shaders.TILE_HEADER if tiled else shaders.HEADER,
            {
                "a": a_slot,
                "params": gains_slot,
                "codes": code_slot,
                "slope": slope_slot,
                "intercept": intercept_slot,
                "x": x_slot,
            },
            {"out": (out, torch.bfloat16, shape)},
            [lit(64 * ((n + 63) // 64) if tiled else 32 * n), blocks],
            64 if tiled else 128,
        )

    def nonempty():
        if n % 64:
            dotted(False)
        else:
            emit_if_else(
                P,
                emit_floordiv(P, rows, lit(16)),
                lambda: dotted(True),
                lambda: dotted(False),
            )

    emit_if_else(
        P,
        rows,
        nonempty,
        lambda: P.emit(
            ReshapeNode(x=P.slot_to_tid(x_slot), out=P.slot_to_tid(out), shape=shape)
        ),
    )
    return out
