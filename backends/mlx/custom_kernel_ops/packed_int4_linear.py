# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLX packed INT4 linear.

The default overload receives BF16 activations after per-token A8 QDQ, unsigned
packed codes and the original FP16 scale/offset. The group_scale overload takes
the activation before QDQ, signed packed codes and fitted FP32 slope/intercept.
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
from executorch.backends.mlx.custom_kernel_ops import (
    packed_int4_linear_shaders as shaders,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    IntOrVid,
    MetalKernelNode,
    ReshapeNode,
)
from torch import nn, Tensor
from torch.fx import Node


def _validate(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> None:
    if x.dtype != torch.bfloat16 or codes.dtype != torch.uint8:
        raise ValueError("packed_int4_linear requires BF16 x and uint8 codes")
    if scale.dtype != torch.float16 or offset.dtype != torch.float16:
        raise ValueError("packed_int4_linear requires FP16 scale and offset")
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


@torch.library.custom_op("mlx::packed_int4_linear", mutates_args=())
def packed_int4_linear(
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


@packed_int4_linear.register_fake
def _fake(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    _validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


def _emit_kernel(
    P, name, source, header, inputs, outputs, grid, threads, template_args
):
    lit = IntOrVid.from_literal
    P.emit(
        MetalKernelNode(
            name="packed_int4_linear_" + name,
            source=source,
            header=header,
            template_arg_names=list(template_args),
            template_arg_kinds=[0] * len(template_args),
            template_arg_values=list(template_args.values()),
            grid=[*grid, lit(1)],
            threadgroup=[lit(threads), lit(1), lit(1)],
            inputs=[P.slot_to_tid(s) for s in inputs.values()],
            input_names=list(inputs),
            outputs=[P.slot_to_tid(s) for s, _, _ in outputs.values()],
            output_names=list(outputs),
            output_shapes_flat=[dim for _, _, dims in outputs.values() for dim in dims],
            output_shape_lengths=[len(dims) for _, _, dims in outputs.values()],
            output_dtypes=[
                torch_dtype_to_scalar_type(dtype) for _, dtype, _ in outputs.values()
            ],
        )
    )


@REGISTRY.register(target=[torch.ops.mlx.packed_int4_linear.default])
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:
    x, codes, scale, offset = (arg.meta["val"] for arg in node.args)
    _validate(x, codes, scale, offset)
    n, packed_k = codes.shape
    k = 2 * packed_k
    group = k // scale.shape[1]
    if not all(isinstance(dim, int) for dim in (n, k, group)):
        raise ValueError("packed_int4_linear requires static weight dimensions")
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    lit = IntOrVid.from_literal
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)

    def emit(name, source, header, grid_x, grid_y, threads, **extra):
        _emit_kernel(
            P,
            name,
            source,
            header,
            dict(zip(("x", "codes", "scales", "offsets"), slots)),
            {"out": (out, x.dtype, [*leading, lit(n)])},
            [lit(grid_x), grid_y],
            threads,
            {"K": k, "N": n, "GS": group, **extra},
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


def _validate_group_scale(x, codes, slope, intercept):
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


@torch.library.custom_op("mlx::packed_int4_linear.group_scale", mutates_args=())
def group_scale_linear(
    x: Tensor, codes: Tensor, slope: Tensor, intercept: Tensor
) -> Tensor:
    _validate_group_scale(x, codes, slope, intercept)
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
def _fake_group_scale(x, codes, slope, intercept):
    _validate_group_scale(x, codes, slope, intercept)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


@REGISTRY.register(target=[torch.ops.mlx.packed_int4_linear.group_scale])
def _lower_group_scale(P: MLXProgramBuilder, node: Node) -> Slot:
    x, codes, slope, intercept = (arg.meta["val"] for arg in node.args)
    _validate_group_scale(x, codes, slope, intercept)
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

    template_args = {"K": k, "N": n, "G": groups}

    def emit_group_dot(tiled):
        # MPP consumes full activation tiles. Padding also makes its last
        # group-scale load valid when dynamic M ends partway through a tile.
        blocks = emit_ceil_div(P, rows, 32) if tiled else rows
        padded = emit_product(P, [blocks, lit(32)]) if tiled else rows
        _emit_kernel(
            P,
            "group_quantize",
            shaders.GROUP_QUANTIZE,
            shaders.GROUP_HEADER,
            {"x": x_slot},
            {
                "a": (a_slot, torch.int8, [padded, lit(k)]),
                "params": (gains_slot, torch.float32, [padded, lit(2), lit(groups)]),
            },
            [lit(256), padded],
            256,
            template_args,
        )
        _emit_kernel(
            P,
            "group_matrix" if tiled else "group_vector",
            shaders.GROUP_MATRIX if tiled else shaders.GROUP_VECTOR,
            shaders.GROUP_TILE_HEADER if tiled else shaders.GROUP_HEADER,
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
            template_args,
        )

    def nonempty():
        if n % 64:
            emit_group_dot(False)
        else:
            emit_if_else(
                P,
                emit_floordiv(P, rows, lit(4)),
                lambda: emit_group_dot(True),
                lambda: emit_group_dot(False),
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
