# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lower TorchAO dynamic INT8 activation / group-256 INT4 weight linears.

Export stores signed K-contiguous INT4 codes and group-major FP16 scale and
bias. Both GPUs run FP16 QMV for short rows, with FP32 accumulation and the
original per-token scale applied before BF16 output. From 5 rows, NAX GPUs
use INT8 x INT4 tensor operations with a fitted row gain. From 16 rows, other
GPUs use FP16 MLX qmm_t with the same weight and activation math as QMV.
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
        raise ValueError("packed_8da4w_linear requires BF16 x and uint8 codes")
    if scale.dtype != torch.float16 or offset.dtype != torch.float16:
        raise ValueError("packed_8da4w_linear requires FP16 scale and offset")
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
    xq = (a * token_scale).bfloat16()

    # Bound eager weight reconstruction memory for wide projections such as lm_head.
    tiles = []
    for start in range(0, codes.shape[0], 128):
        rows = slice(start, start + 128)
        p = codes[rows]
        q = torch.stack((p & 15, p >> 4), dim=-1).reshape(
            p.shape[0], scale.shape[1], -1
        )
        w = (q.float() + offset[rows, :, None].float()) * scale[rows, :, None].float()
        tiles.append(torch.nn.functional.linear(xq, w.flatten(1).bfloat16()))
    return torch.cat(tiles, dim=-1)


@packed_8da4w_linear.register_fake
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


def _device_has_nax(P):
    # Resolve the branch on the executing GPU, including for cross-device exports.
    key = "packed_int4_linear_device_has_nax"
    first_use = key not in P.extra_constants
    flag = P.make_or_get_constant(key, torch.tensor(0, dtype=torch.int32))
    if first_use:
        one = IntOrVid.from_literal(1)
        _emit_kernel(
            P,
            "device_has_nax",
            "out[0] = ET_MLX_DEVICE_HAS_NAX;",
            "",
            {"initial": flag},
            {"out": (flag, torch.int32, [one])},
            [one, one],
            1,
            {"ET_MLX_DEVICE_HAS_NAX": False},
            init=True,
        )
    return flag


def _qmm_coefficients(P: MLXProgramBuilder, flag: Slot, coefficients):
    parameters = {}
    # Materialize each constant transpose once, only on devices that use QMM.
    _, has_nax = P.make_tmp_value_slot()
    P.emit_init(ItemIntNode(x=P.slot_to_tid(flag), out=P.slot_to_vid(has_nax)))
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
            cond=P.to_int_or_vid(has_nax),
            then_chain_idx=skip,
            else_chain_idx=prepare,
        )
    )
    return parameters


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


@REGISTRY.register_support_check(target=torch.ops.mlx.packed_8da4w_linear.default)
def _supported(P: MLXProgramBuilder, node: Node) -> bool:
    # Partitioning must never repack or retain the checkpoint's weights.
    _validated_weight_shapes(node)
    return True


def _prepare_weights(P, weight_nodes, slots, n, k, group):
    """Pack one set of shared weights for all three kernels."""
    if not (
        group == 256
        and n % 64 == 0
        and n * k < 2**31
        and all(
            w.op == "placeholder" and slot.id_space == IdSpace.Constant
            for w, slot in zip(weight_nodes, slots[1:])
        )
    ):
        raise ValueError(
            "packed_8da4w_linear requires constant group-256 weights, "
            "N divisible by 64 and N*K < 2**31"
        )

    (code_key, original), (scale_key, ws), (offset_key, wo) = (
        P.get_placeholder_target_and_tensor(w) for w in weight_nodes
    )
    bias = ((wo.float() + 8) * ws.float()).half()
    if not _weights_fit_fp16(ws, wo, bias):
        raise ValueError("packed_8da4w_linear weights exceed the supported FP16 range")

    # Length-prefix the scale key to distinguish pairs of buffer names.
    bias_key = f"{len(scale_key)}:{scale_key}{offset_key}_affine_bias"
    scale_key += "_group_major"
    slots = [
        slots[0],
        P.make_or_get_constant(code_key + "_signed_int4", original ^ 0x88),
        P.make_or_get_constant(scale_key, ws.T.contiguous()),
        P.make_or_get_constant(bias_key, bias.T.contiguous()),
    ]
    for w in dict.fromkeys(weight_nodes):
        if len(w.users) == 1:
            P.release_placeholder_tensor(w)
    return slots, (scale_key, bias_key)


@REGISTRY.register(target=torch.ops.mlx.packed_8da4w_linear.default)
def _lower(P: MLXProgramBuilder, node: Node) -> Slot:
    (n, packed_k), (_, groups) = _validated_weight_shapes(node)
    slots = P.args(node)
    out = P.make_or_get_slot(node)
    leading = emit_shape(P, node.args[0], slots[0], end_dim=-1)
    rows = emit_product(P, leading)
    k = 2 * packed_k
    group = k // groups
    lit = IntOrVid.from_literal

    slots, (scale_key, bias_key) = _prepare_weights(
        P, node.args[1:], slots, n, k, group
    )

    def int8_prefill():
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
            {"K": k, "G": groups},
        )
        _emit_kernel(
            P,
            "prefill_matrix",
            shaders.INT8_INT4_AFFINE_GEMM,
            shaders.INT8_INT4_HEADER,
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
            {"N": n, "K": k, "G": groups},
        )

    def activation_codes_fp16():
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
        return x, token_scale

    def qmv(x, token_scale):
        lanes = 32 if k >= 16384 else 8
        _emit_kernel(
            P,
            "qmv",
            shaders.QMV,
            shaders.SIGNED_INT4_HEADER,
            {
                "x": x,
                "codes": slots[1],
                "scales": slots[2],
                "coefficients": slots[3],
                "s": token_scale,
            },
            {"out": (out, torch.bfloat16, [*leading, lit(n)])},
            [lit(n * lanes), emit_ceil_div(P, rows, 4)],
            64,
            {"N": n, "K": k, "KL": lanes},
        )

    def qmm(x, token_scale, flag):
        # MLX qmm_t reads row-major [N, K/G] weight coefficients.
        coefficients = _qmm_coefficients(
            P,
            flag,
            (
                ("scales", slots[2], scale_key),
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

    def nonempty():
        # Below five rows both devices use the same vector kernel.
        nax_rows = emit_floordiv(P, rows, lit(5))
        if not nax_rows.is_vid and nax_rows.literal == 0:
            qmv(*activation_codes_fp16())
            return
        flag = _device_has_nax(P)
        _, has_nax = P.make_tmp_value_slot()
        P.emit(ItemIntNode(x=P.slot_to_tid(flag), out=P.slot_to_vid(has_nax)))

        def fp16():
            q, s = activation_codes_fp16()
            emit_if_else(
                P,
                emit_floordiv(P, rows, lit(16)),
                lambda: qmm(q, s, flag),
                lambda: qmv(q, s),
            )

        use_int8 = emit_product(P, [nax_rows, P.to_int_or_vid(has_nax)])
        emit_if_else(P, use_int8, int8_prefill, fp16)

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
