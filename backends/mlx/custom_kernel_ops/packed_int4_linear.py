# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Groupwise packed INT4 linear with BF16 activations.

Two unsigned weight codes share each byte, with the even column in the low
nibble. For each output row and group, the FP16 scale and fractional offset
reconstruct the weight as (code + offset) * scale. The BF16 dot rounds each
reconstructed weight before multiplication.

packed_int4_linear consumes post-QDQ activations. packed_8da4w_linear takes
raw BF16 activations and quantizes each token to signed INT8 with an FP16-rounded
scale. The BF16 path rounds the reconstructed activations and weights before the
dot. On GPUs without NAX, eligible prefill uses MLX's stock FP16 affine matmul on
BF16-rounded activations. Each half of a 256-weight group shares its original
scale and an FP16 bias computed from the original scale and offset.
On NAX GPUs, at least 16 rows and constant group-256 weights with N divisible
by 64 and N*K < 2**31 select an INT8 × INT4 affine GEMM. It fits one gain per
token and applies weight scales and offsets after the integer dots. Consequently
changing the device or the number of rows in a batch can change logits.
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
    AbsNode,
    AsTypeNode,
    BitwiseXorNode,
    DivideNode,
    EqualNode,
    FloorNode,
    IntOrVid,
    ItemIntNode,
    Log2Node,
    MaxNode,
    MetalKernelNode,
    MultiplyNode,
    PowerNode,
    QuantizedMatmulNode,
    RepeatNode,
    ReshapeNode,
    TransposeNode,
    WhereNode,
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


def _fp16_weights_in_range(scale: Tensor, offset: Tensor) -> bool:
    # The QMM normalizes each activation row to a peak below two. Bound
    # every possible dot using the endpoints of each unsigned INT4 group.
    limit = torch.finfo(torch.float16)
    s = scale.float().abs()
    z = offset.float()
    peak = torch.maximum(z.abs(), (z + 15).abs()) * s
    return bool(
        ((peak == 0) | (peak >= limit.tiny)).all()
        and (peak.sum(dim=1) * (2 * 256) < limit.max).all()
    )


def _qmm_device_flag(P):
    # Resolve the branch on the executing GPU, including for cross-device exports.
    key = "packed_int4_linear_use_fp16_qmm"
    first_use = key not in P.extra_constants
    flag = P.make_or_get_constant(key, torch.tensor(0, dtype=torch.int32))
    if first_use:
        one = IntOrVid.from_literal(1)
        _emit_kernel(
            P,
            "use_fp16_qmm",
            "out[0] = PACKED_INT4_USE_QMM;",
            shaders.PREFILL_FEATURES,
            {"initial": flag},
            {"out": (flag, torch.int32, [one])},
            [one, one],
            1,
            {_NAX_ARG: False},
            init=True,
        )
    return flag


def _read_flag(P, flag):
    _, value = P.make_tmp_value_slot()
    P.emit(ItemIntNode(x=P.slot_to_tid(flag), out=P.slot_to_vid(value)))
    return P.to_int_or_vid(value)


def _tmp_tensor(P, op, **inputs):
    _, slot = P.make_tmp_slot()
    out = P.slot_to_tid(slot)
    P.emit(op(out=out, **inputs))
    return out


def _prepare_qmm_weights(P, flag, slots, first_codes, qparam_keys):
    # The code slot is shared by decode and prefill. Convert it exactly once,
    # also when multiple linears use the same codes with different coefficients.
    codes, scales, offsets = map(P.slot_to_tid, slots[1:])
    qparams = None
    new_scale = new_bias = False
    if qparam_keys is not None:
        scale_key, offset_key = qparam_keys
        scale_name = scale_key + "_qmm_scale128"
        bias_name = f"{len(scale_key)}:{scale_key}{offset_key}_qmm_bias128"
        new_scale = scale_name not in P.extra_constants
        new_bias = bias_name not in P.extra_constants
        placeholder = torch.tensor(0, dtype=torch.float16)
        qparams = tuple(
            P.slot_to_tid(P.make_or_get_constant(key, placeholder))
            for key in (scale_name, bias_name)
        )

    def prepare():
        if first_codes:
            mask = P.make_or_get_constant(
                "packed_int4_sign_mask", torch.tensor(0x88888888, dtype=torch.uint32)
            )
            P.emit(BitwiseXorNode(a=codes, b=P.slot_to_tid(mask), out=codes))
        if new_scale or new_bias:
            scale = _tmp_tensor(P, TransposeNode, x=scales, perm=[1, 0])
            twice = IntOrVid.from_literal(2)
            if new_scale:
                P.emit(RepeatNode(x=scale, repeats=twice, axis=1, out=qparams[0]))
            if new_bias:
                fp32 = torch_dtype_to_scalar_type(torch.float32)
                s = _tmp_tensor(P, AsTypeNode, x=scale, scalar_type=fp32)
                z = _tmp_tensor(P, AsTypeNode, x=offsets, scalar_type=fp32)
                bias = _tmp_tensor(P, MultiplyNode, a=s, b=z)
                bias = _tmp_tensor(
                    P,
                    AsTypeNode,
                    x=bias,
                    scalar_type=torch_dtype_to_scalar_type(torch.float16),
                )
                P.emit(RepeatNode(x=bias, repeats=twice, axis=1, out=qparams[1]))

    if first_codes or new_scale or new_bias:
        with P.init_chain():
            emit_if_else(P, _read_flag(P, flag), prepare, lambda: None)
    return qparams


def _emit_qmm_prefill(P, x, codes, qparams, out):
    def scalar(value):
        return P.slot_to_tid(
            P.make_or_get_constant(
                f"packed_int4_fp32_{value}", torch.tensor(value, dtype=torch.float32)
            )
        )

    def cast(x, dtype):
        return _tmp_tensor(
            P, AsTypeNode, x=x, scalar_type=torch_dtype_to_scalar_type(dtype)
        )

    x = cast(P.slot_to_tid(x), torch.float32)
    magnitude = _tmp_tensor(P, AbsNode, x=x)
    peak = _tmp_tensor(P, MaxNode, x=magnitude, axes=[-1], keepdims=True)
    zero = _tmp_tensor(P, EqualNode, a=peak, b=scalar(0))
    peak = _tmp_tensor(P, WhereNode, condition=zero, x=scalar(1), y=peak)
    log_peak = _tmp_tensor(P, Log2Node, x=peak)
    exponent = _tmp_tensor(P, FloorNode, x=log_peak)
    row_scale = _tmp_tensor(P, PowerNode, a=scalar(2), b=exponent)
    scaled = _tmp_tensor(P, DivideNode, a=x, b=row_scale)
    y = _tmp_tensor(
        P,
        QuantizedMatmulNode,
        x=cast(scaled, torch.float16),
        w=P.slot_to_tid(codes),
        scales=qparams[0],
        biases=qparams[1],
        group_size=128,
        bits=4,
        mode="affine",
        transpose=True,
    )
    y = _tmp_tensor(P, MultiplyNode, a=cast(y, torch.float32), b=row_scale)
    P.emit(
        AsTypeNode(
            x=y,
            out=P.slot_to_tid(out),
            scalar_type=torch_dtype_to_scalar_type(torch.bfloat16),
        )
    )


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

    # The NAX instruction accepts signed INT4 with signed INT8. Store
    # recentered codes, group-major scales and an FP32 affine bias for prefill.
    # Both decode and prefill read the same device-native code slot after init.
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
        slots = list(slots)
        packed_key = code_key + "_signed_int4_words"
        codes_slot = P.slot_manager.get_slot(packed_key)
        first_codes = codes_slot is None
        if first_codes:
            words = (original.contiguous() ^ 0x88).view(torch.uint32)
            codes_slot = P.make_or_get_constant(packed_key, words)
        slots[1] = codes_slot
        slots[2] = P.make_or_get_constant(scale_key + "_group_major", ws.T.contiguous())
        flag = _qmm_device_flag(P)
        can_prefill = rows.is_vid or rows.literal >= 16
        qparams = _prepare_qmm_weights(
            P,
            flag,
            slots,
            first_codes,
            (
                (scale_key, offset_key)
                if can_prefill and _fp16_weights_in_range(ws, wo)
                else None
            ),
        )
        for w, key in zip(weight_nodes[:2], (code_key, scale_key)):
            # A single FX consumer can use the same buffer for scale and offset.
            if key != offset_key and len(w.users) == 1:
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
                (
                    "#define PREPACKED_INT4 1\n" + shaders.PREFILL_FEATURES + header
                    if prepacked
                    else header
                ),
                {
                    "x": x_slot,
                    "codes": slots[1],
                    "scales": slots[2],
                    "offsets": slots[3],
                },
                {"out": (out, torch.bfloat16, [*leading, lit(n)])},
                [lit(grid_x), grid_y],
                threads,
                {
                    "K": k,
                    "N": n,
                    "GS": group,
                    **({_NAX_ARG: False} if prepacked else {}),
                    **extra,
                },
            )

        _dispatch_bf16_linear(P, rows, n, k, emit, small_only=prepacked)

    def packed_prefill():
        # Length-prefix the scale key so distinct pairs of buffer names never alias.
        bias = P.make_or_get_constant(
            f"{len(scale_key)}:{scale_key}{offset_key}_affine_bias",
            ((wo.float() + 8) * ws.float()).T.contiguous(),
        )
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
            shaders.PREFILL_FEATURES + shaders.ACTIVATION_HEADER,
            {"x": slots[0]},
            {
                "token_scale": (token_scale, torch.float32, [padded]),
                "a": (a, torch.int8, [padded, lit(k)]),
                "sums": (sums, torch.float32, [padded, lit(groups)]),
                "gain": (gain, torch.float32, [padded]),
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
            {"N": n, "K": k, "G": groups, "GS": group, _NAX_ARG: False},
        )

    def qmm_prefill():
        x = _emit_activation_qdq(P, slots[0], leading, k, rows)
        _emit_qmm_prefill(P, x, slots[1], qparams, out)

    def prefill():
        if qparams is not None:
            emit_if_else(P, _read_flag(P, flag), qmm_prefill, packed_prefill)
        else:
            packed_prefill()

    def prepacked_linear():
        emit_if_else(P, emit_floordiv(P, rows, lit(16)), prefill, packed_linear)

    emit_if_else(
        P,
        rows,
        prepacked_linear if prepacked else packed_linear,
        lambda: P.emit(
            ReshapeNode(
                x=P.slot_to_tid(slots[0]),
                out=P.slot_to_tid(out),
                shape=[*leading, lit(n)],
            )
        ),
    )
    return out
