# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Groupwise packed INT4 linear with BF16 activations.

The input checkpoint stores two unsigned codes per byte, even K in the low
nibble, and reconstructs weights as (code + offset) * scale. For eligible
constant linears, export converts each code to signed INT4 and stores FP16
scale and bias in [group, output_channel] order. The bias is (offset + 8) *
scale rounded once to FP16. All paths using those constants reconstruct
signed_code * scale + bias. Other linears retain the checkpoint operands.

packed_int4_linear consumes post-QDQ activations. packed_8da4w_linear
quantizes each raw BF16 token row to signed INT8 with an FP16-rounded scale.
For at least 16 rows, constant group-256 weights with N divisible by 64
and N*K < 2**31 can use accelerated prefill. NAX GPUs fit one gain per token
and apply it after the scaled integer group dots and bias correction.
On GPUs without NAX, MLX qmm_t multiplies FP16 activation codes by FP16
weight tiles. The original token scale multiplies the FP32 result before BF16
output rounding.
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
    ContiguousNode,
    IfNode,
    IntOrVid,
    ItemIntNode,
    MetalKernelNode,
    ReshapeNode,
    TransposeNode,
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
    k = 2 * packed_k
    groups = scale.shape[1]
    if k % groups or k // groups not in (32, 64, 128, 256):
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


@torch.library.custom_op("mlx::packed_8da4w_linear", mutates_args=())
def packed_8da4w_linear(
    x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor
) -> Tensor:
    """Quantize each BF16 activation row to INT8 before the packed linear."""
    _validate(x, codes, scale, offset)
    xf = x.float()
    token_scale = (xf.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24)
    token_scale = token_scale.half().float()
    a = (xf / token_scale).round().clamp(-127, 127)
    return packed_int4_linear((a * token_scale).bfloat16(), codes, scale, offset)


@packed_8da4w_linear.register_fake
@packed_int4_linear.register_fake
def _fake(x: Tensor, codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    _validate(x, codes, scale, offset)
    return x.new_empty((*x.shape[:-1], codes.shape[0]))


def _emit_kernel(
    P,
    name,
    source,
    header,
    inputs,
    outputs,
    grid,
    threads,
    template_args,
    *,
    init=False,
):
    lit = IntOrVid.from_literal
    emit = P.emit_init if init else P.emit
    emit(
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


def _dispatch_bf16_linear(P, rows, n, k, emit, *, small_only):
    """Select the BF16 dot kernel for the runtime row count and static K."""
    lit = IntOrVid.from_literal

    def scalar():
        emit("scalar", shaders.SCALAR, shaders.HEADER, 32 * n, rows, 32 * min(n, 4))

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
    if small_only or k % 64:
        small()
    else:
        emit_if_else(P, emit_floordiv(P, rows, lit(16)), tiled, small)


def _emit_activation_qdq(P, x, leading, k, rows):
    lit = IntOrVid.from_literal
    _, xq = P.make_tmp_slot()
    _emit_kernel(
        P,
        "activation_qdq",
        shaders.ACTIVATION_QDQ,
        shaders.ACTIVATION_HEADER,
        {"x": x},
        {"xq": (xq, torch.bfloat16, [*leading, lit(k)])},
        [lit(256), rows],
        256,
        {"K": k},
    )
    return xq


def _weights_fit_fp16(scale: Tensor, offset: Tensor, bias: Tensor) -> bool:
    # Both extrema and the level closest to zero occur at known INT4 codes.
    alpha = scale.float()
    s = alpha.abs()
    z = offset.float()
    peak = torch.maximum(z.abs(), (z + 15).abs()) * s
    beta = bias.float()
    packed_peak = torch.maximum((beta - 8 * alpha).abs(), (beta + 7 * alpha).abs())
    nearest = (z + (-z).round().clamp(0, 15)).abs() * s
    return bool(
        (
            (peak <= torch.finfo(torch.float16).max)
            & (packed_peak <= torch.finfo(torch.float16).max)
            & ((peak == 0) | (peak >= torch.finfo(torch.float16).tiny))
            & ((nearest == 0) | (nearest >= 2**-24))
        ).all()
    )


def _qmm_device_flag(P):
    # Resolve the branch on the executing GPU, including for cross-device exports.
    key = "packed_int4_linear_use_postscale_qmm"
    first_use = key not in P.extra_constants
    flag = P.make_or_get_constant(key, torch.tensor(0, dtype=torch.int32))
    if first_use:
        one = IntOrVid.from_literal(1)
        _emit_kernel(
            P,
            "use_postscale_qmm",
            "out[0] = ET_MLX_HAS_QUANTIZED_HEADER && !ET_MLX_DEVICE_HAS_NAX;",
            "",
            {"initial": flag},
            {"out": (flag, torch.int32, [one])},
            [one, one],
            1,
            {_NAX_ARG: False, "ET_MLX_HAS_QUANTIZED_HEADER": False},
            init=True,
        )
    return flag


def _qmm_coefficients(P: MLXProgramBuilder, flag: Slot, coefficients):
    parameters = {}
    # Materialize each constant transpose once, only on devices that use QMM.
    _, enabled = P.make_tmp_value_slot()
    P.emit_init(ItemIntNode(x=P.slot_to_tid(flag), out=P.slot_to_vid(enabled)))
    with P.new_chain() as prepare:
        for name, slot, key in coefficients:
            cache_key = key + "_qmm_row_major"
            first_use = cache_key not in P.extra_constants
            dst = P.make_or_get_constant(
                cache_key, torch.tensor(0, dtype=torch.float16)
            )
            if first_use:
                _, view = P.make_tmp_slot()
                P.emit(
                    TransposeNode(
                        x=P.slot_to_tid(slot), perm=[1, 0], out=P.slot_to_tid(view)
                    )
                )
                P.emit(ContiguousNode(x=P.slot_to_tid(view), out=P.slot_to_tid(dst)))
            parameters[name] = dst
    with P.new_chain() as skip:
        pass
    P.emit_init(
        IfNode(
            cond=P.to_int_or_vid(enabled),
            then_chain_idx=prepare,
            else_chain_idx=skip,
        )
    )
    return parameters


_PACKED_OPS = (
    torch.ops.mlx.packed_int4_linear.default,
    torch.ops.mlx.packed_8da4w_linear.default,
)
_NAX_ARG = "ET_MLX_DEVICE_HAS_NAX"


def _validated_weight_shapes(node: Node) -> tuple[torch.Size, torch.Size]:
    if len(node.args) != 4 or not all(
        isinstance(arg, Node) and isinstance(arg.meta.get("val"), Tensor)
        for arg in node.args
    ):
        raise ValueError("packed INT4 linear requires four tensor arguments")
    x, codes, scale, offset = (arg.meta["val"] for arg in node.args)
    if not all(isinstance(d, int) for d in (*codes.shape, *scale.shape, *offset.shape)):
        raise ValueError("packed INT4 linear requires static weight dimensions")
    _validate(x, codes, scale, offset)
    return codes.shape, scale.shape


@REGISTRY.register_support_check(target=_PACKED_OPS)
def _supported(P: MLXProgramBuilder, node: Node) -> bool:
    # Partitioning must never repack or retain the checkpoint's weights.
    try:
        _validated_weight_shapes(node)
    except ValueError:
        return False
    return True


@REGISTRY.register(target=_PACKED_OPS)
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:
    (n, packed_k), (_, groups) = _validated_weight_shapes(node)
    raw = node.target.name() == "mlx::packed_8da4w_linear"
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)
    k = 2 * packed_k
    group = k // groups
    lit = IntOrVid.from_literal

    # Represent each group as weight = signed_code * scale + bias.
    weight_nodes = node.args[1:]
    prepacked = (
        raw
        and group == 256
        and n % 64 == 0
        and n * k < 2**31
        and all(
            w.op == "placeholder" and slot.id_space == IdSpace.Constant
            for w, slot in zip(weight_nodes, slots[1:])
        )
    )
    if prepacked:
        (code_key, original), (scale_key, ws), (offset_key, wo) = (
            P.get_placeholder_target_and_tensor(w) for w in weight_nodes
        )
        bias = ((wo.float() + 8) * ws.float()).half()
        prepacked = _weights_fit_fp16(ws, wo, bias)
    if prepacked:
        slots = list(slots)
        slots[1] = P.make_or_get_constant(code_key + "_signed_int4", original ^ 0x88)
        slots[2] = P.make_or_get_constant(scale_key + "_group_major", ws.T.contiguous())
        # Length-prefix the scale key to distinguish pairs of buffer names.
        bias_key = f"{len(scale_key)}:{scale_key}{offset_key}_affine_bias"
        slots[3] = P.make_or_get_constant(bias_key, bias.T.contiguous())
        for w in dict.fromkeys(weight_nodes):
            if len(w.users) == 1:
                P.release_placeholder_tensor(w)

    def packed_linear():
        x_slot = (
            _emit_activation_qdq(P, slots[0], leading, k, rows) if raw else slots[0]
        )

        def emit(name, source, header, grid_x, grid_y, threads, **extra):
            _emit_kernel(
                P,
                name + "_prepacked" if prepacked else name,
                source,
                "#define PREPACKED_INT4 1\n" + header if prepacked else header,
                {
                    "x": x_slot,
                    "codes": slots[1],
                    "scales": slots[2],
                    "coefficients": slots[3],
                },
                {"out": (out, torch.bfloat16, [*leading, lit(n)])},
                [lit(grid_x), grid_y],
                threads,
                {"K": k, "N": n, "GS": group, **extra},
            )

        _dispatch_bf16_linear(P, rows, n, k, emit, small_only=prepacked)

    def packed_prefill():
        blocks = emit_ceil_div(P, rows, 64)
        padded = emit_product(P, [blocks, lit(64)])
        _, a = P.make_tmp_slot()
        _, row_scale = P.make_tmp_slot()
        _, sums = P.make_tmp_slot()
        _emit_kernel(
            P,
            "quantize_per_token_int8",
            shaders.QUANTIZE_PER_TOKEN_INT8,
            shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {
                "row_scale": (row_scale, torch.float32, [padded]),
                "a": (a, torch.int8, [padded, lit(k)]),
                "sums": (sums, torch.float32, [padded, lit(groups)]),
            },
            [lit(256), padded],
            256,
            {"K": k, "G": groups, _NAX_ARG: False},
        )
        _emit_kernel(
            P,
            "prefill_matrix",
            shaders.PREFILL_MATRIX,
            shaders.PREFILL_HEADER,
            {
                "activations": a,
                "row_scale": row_scale,
                "sums": sums,
                "codes": slots[1],
                "scales": slots[2],
                "coefficients": slots[3],
                "x": slots[0],
            },
            {"out": (out, torch.bfloat16, [*leading, lit(n)])},
            [lit(128 * (n // 64)), blocks],
            128,
            {"N": n, "K": k, "G": groups, "GS": group, _NAX_ARG: False},
        )

    def qmm_prefill(flag):
        # qmm_t takes a row-major [M, K] input and [N, K/G] coefficients.
        _, x = P.make_tmp_slot()
        _, token_scale = P.make_tmp_slot()
        _emit_kernel(
            P,
            "activation_codes_fp16",
            shaders.ACTIVATION_CODES_FP16,
            shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {
                "q": (x, torch.float16, [rows, lit(k)]),
                "s": (token_scale, torch.float32, [rows]),
            },
            [lit(256), rows],
            256,
            {"K": k},
        )
        coefficients = _qmm_coefficients(
            P,
            flag,
            (
                ("scales", slots[2], scale_key + "_group_major"),
                ("biases", slots[3], bias_key),
            ),
        )
        _, acc = P.make_tmp_slot()
        _emit_kernel(
            P,
            "qmm_t",
            shaders.QMM_T,
            shaders.QMM_HEADER,
            {"x": x, "codes": slots[1], **coefficients},
            {"out": (acc, torch.float32, [rows, lit(n)])},
            [lit(128 * (n // 64)), emit_ceil_div(P, rows, 64)],
            128,
            {},
        )
        _emit_kernel(
            P,
            "restore_token_scale",
            shaders.RESTORE_TOKEN_SCALE,
            "",
            {"acc": acc, "s": token_scale},
            {"out": (out, torch.bfloat16, [*leading, lit(n)])},
            [lit(n // 4), rows],
            128,
            {"N": n},
        )

    def prefill():
        flag = _qmm_device_flag(P)
        _, use_qmm = P.make_tmp_value_slot()
        P.emit(ItemIntNode(x=P.slot_to_tid(flag), out=P.slot_to_vid(use_qmm)))
        emit_if_else(
            P, P.to_int_or_vid(use_qmm), lambda: qmm_prefill(flag), packed_prefill
        )

    def nonempty():
        if prepacked:
            emit_if_else(P, emit_floordiv(P, rows, lit(16)), prefill, packed_linear)
        else:
            packed_linear()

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
