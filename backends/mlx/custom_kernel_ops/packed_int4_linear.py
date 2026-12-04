# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLX packed INT4 linear.

The default overload takes post-QDQ activations. The raw overload quantizes the
activations once. For eligible prefill shapes, the shader uses an INT8 × INT4
affine GEMM on NAX-capable GPUs and the BF16 dot on other devices.
Both paths consume the original packed weights and FP16 checkpoint metadata.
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
from executorch.backends.mlx.builder.slot_manager import IdSpace, Slot
from executorch.backends.mlx.custom_kernel_ops import (
    packed_int4_linear_shaders as shaders,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    IntOrVid,
    MetalKernelNode,
    ReshapeNode,
)
from torch import Tensor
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
            template_arg_kinds=[
                1 if isinstance(v, bool) else 0 for v in template_args.values()
            ],
            template_arg_values=[int(v) for v in template_args.values()],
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
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)

    _emit_exact(P, slots, out, leading, rows, n, k, group)
    return out


def _emit_exact(P, slots, out, leading, rows, n, k, group, *, signed=False):
    lit = IntOrVid.from_literal

    def emit(name, source, header, grid_x, grid_y, threads, **extra):
        _emit_kernel(
            P,
            name,
            source,
            "#define SIGNED_NIBBLES 1\n" + header if signed else header,
            dict(zip(("x", "codes", "scales", "offsets"), slots)),
            {"out": (out, torch.bfloat16, [*leading, lit(n)])},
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


def packed_int4_linear_raw(x, codes, scale, offset):
    return torch.ops.mlx.packed_int4_linear.raw(x.bfloat16(), codes, scale, offset)


@torch.library.custom_op("mlx::packed_int4_linear.raw", mutates_args=())
def _raw(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    """Quantize the raw activation once using the checkpoint reference."""
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        quantize_per_token_int8,
    )

    q, s = quantize_per_token_int8(x)
    return packed_int4_linear((q * s).bfloat16(), codes, scale, offset)


_raw.register_fake(_fake)


@REGISTRY.register(target=[torch.ops.mlx.packed_int4_linear.raw])
def _lower_raw(P: MLXProgramBuilder, node: Node) -> Slot:
    x, codes, scale, offset = (arg.meta["val"] for arg in node.args)
    _validate(x, codes, scale, offset)
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)
    n, packed_k = codes.shape
    k = 2 * packed_k
    group = k // scale.shape[1]
    lit = IntOrVid.from_literal

    # The NAX instruction accepts signed INT4 with signed INT8. Store a
    # single recentered copy and flip the sign bit in registers for BF16 dots.
    weight_nodes = node.args[1:]
    signed = (
        group == 256
        and n % 64 == 0
        and all(
            w.op == "placeholder" and slot.id_space == IdSpace.Constant
            for w, slot in zip(weight_nodes, slots[1:])
        )
    )
    if signed:
        (code_key, original), (scale_key, ws), (offset_key, wo) = (
            P.get_placeholder_target_and_tensor(w) for w in weight_nodes
        )
        slots = list(slots)
        slots[1] = P.make_or_get_constant(code_key + "_signed_int4", original ^ 0x88)
        slots[2] = P.make_or_get_constant(scale_key + "_group_major", ws.T.contiguous())
        for w in weight_nodes[:2]:
            if len(w.users) == 1:
                P.release_placeholder_tensor(w)

    def exact():
        _, xq = P.make_tmp_slot()
        _emit_kernel(
            P,
            "activation_qdq",
            shaders.ACTIVATION_QDQ,
            shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {"xq": (xq, torch.bfloat16, [*leading, lit(k)])},
            [lit(256), rows],
            256,
            {"K": k},
        )
        _emit_exact(P, [xq, *slots[1:]], out, leading, rows, n, k, group, signed=signed)

    def prefill():
        # Compute the offset contribution with a small [M,G] @ [G,N]
        # product. The integer dot's inner loop only applies the weight scale.
        bias = P.make_or_get_constant(
            f"{scale_key}_{offset_key}_affine_bias",
            ((wo.float() + 8) * ws.float()).T.contiguous(),
        )
        groups = k // group
        blocks = emit_ceil_div(P, rows, 64)
        padded = emit_product(P, [blocks, lit(64)])
        _, a = P.make_tmp_slot()
        _, token_scale = P.make_tmp_slot()
        _, sums = P.make_tmp_slot()
        _, gain = P.make_tmp_slot()
        _emit_kernel(
            P,
            "quantize_per_token_int8",
            shaders.QUANTIZE_PER_TOKEN_INT8,
            shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {
                "token_scale": (token_scale, torch.float32, [padded]),
                "a": (a, torch.int8, [padded, lit(k)]),
                "sums": (sums, torch.float32, [padded, lit(groups)]),
                "gain": (gain, torch.float32, [padded]),
            },
            [lit(256), padded],
            256,
            {"K": k, "G": groups, "ET_MLX_DEVICE_HAS_NAX": False},
        )
        _emit_kernel(
            P,
            "prefill_matrix",
            shaders.PREFILL_MATRIX,
            shaders.PREFILL_HEADER,
            {
                "activations": a,
                "token_scale": token_scale,
                "offsets": slots[3],
                "sums": sums,
                "gain": gain,
                "codes": slots[1],
                "scales": slots[2],
                "biases": bias,
                "x": slots[0],
            },
            {"out": (out, torch.bfloat16, [*leading, lit(n)])},
            [lit(128 * (n // 64)), blocks],
            128,
            {"N": n, "K": k, "G": groups, "GS": group, "ET_MLX_DEVICE_HAS_NAX": False},
        )

    def nonempty():
        if signed:
            emit_if_else(P, emit_floordiv(P, rows, lit(16)), prefill, exact)
        else:
            exact()

    emit_if_else(
        P,
        rows,
        nonempty,
        lambda: P.emit(
            ReshapeNode(
                x=P.slot_to_tid(slots[0]),
                out=P.slot_to_tid(out),
                shape=[*leading, lit(n)],
            )
        ),
    )
    return out
