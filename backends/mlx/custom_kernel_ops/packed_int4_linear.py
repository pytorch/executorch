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
dot. For wide prefill without NAX, representable BF16 operands are normalized
to FP16 with exact powers of two for an FP32-accumulating matrix multiply.
On NAX GPUs, at least 16 rows and constant group-256 weights with N divisible
by 64 and N*K < 2**31 select an INT8 × INT4 affine GEMM. It fits one gain per
token and applies weight scales and offsets after the integer dots. Consequently
changing the device or the number of rows in a batch can change logits. Set the
MLX load option enable_nax to false to use the BF16 path for every row count.
On GPUs without NAX, a single token can use two fitted weight slopes and a
bias per group. Its reconstructed activations still round to BF16 before the dot.
"""

import math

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
    IfNode,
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


def _normal_fp16_shift(scale: Tensor, offset: Tensor) -> int | None:
    """Find a power of two that maps all nonzero BF16 weights to normal FP16."""
    scale = scale.float().abs()
    offset = offset.float()
    # The furthest endpoint and the closest nonzero integer code bound all 16
    # entries. When the nearest reconstructs zero, its neighbor is one code away.
    furthest = torch.maximum(offset.abs(), (offset + 15).abs())
    nearest = (offset + (-offset).round().clamp(0, 15)).abs()
    smallest = (torch.where(nearest == 0, 1.0, nearest) * scale).bfloat16()
    largest = (furthest * scale).amax().bfloat16().item()
    if not math.isfinite(largest):
        return None
    if largest == 0:
        return 0
    least = smallest.masked_fill(scale == 0, math.inf).amin().item()
    lo = -14 - (math.frexp(least)[1] - 1)
    hi = 15 - (math.frexp(largest)[1] - 1)
    return min(max(0, lo), hi) if lo <= hi else None


def _emit_scaled_prefill(P, slots, out, leading, rows, n, k, shift):
    lit = IntOrVid.from_literal
    blocks = emit_ceil_div(P, rows, 64)
    padded = emit_product(P, [blocks, lit(64)])
    _, a = P.make_tmp_slot()
    _, gain = P.make_tmp_slot()
    _, w = P.make_tmp_slot()
    _emit_kernel(
        P,
        "normalize_fp16_activations",
        shaders.NORMALIZE_ACTIVATIONS,
        shaders.ACTIVATION_HEADER,
        {"x": slots[0]},
        {
            "a": (a, torch.float16, [padded, lit(k)]),
            "gain": (gain, torch.float32, [padded]),
        },
        [lit(256), padded],
        256,
        {"K": k},
    )
    _emit_kernel(
        P,
        "unpack_fp16_weights",
        shaders.UNPACK_SCALED_WEIGHTS,
        "#define PREPACKED_INT4 1\n" + shaders.HEADER,
        {"codes": slots[1], "scales": slots[2], "offsets": slots[3]},
        {"w": (w, torch.float16, [lit(n), lit(k)])},
        [lit(n * (k // 8)), lit(1)],
        128,
        {"N": n, "K": k, "GS": 256, "SHIFT": shift},
    )
    _emit_kernel(
        P,
        "scaled_fp16_gemm",
        shaders.SCALED_FP16_GEMM,
        shaders.TILE_HEADER,
        {"a": a, "w": w, "gain": gain, "x": slots[0]},
        {"out": (out, torch.bfloat16, [*leading, lit(n)])},
        [lit(128 * (n // 64)), blocks],
        128,
        {"N": n, "K": k, "SHIFT": shift},
    )


def _select_prefill(P, slots, out, leading, rows, n, k, ws, wo, emit_existing):
    # Expanding weights pays off for long prompts. Bound the transient
    # matrix to 512 MiB, including for larger user-provided projections.
    if n * k > (512 << 20) // 2:
        return emit_existing()
    shift = _normal_fp16_shift(ws, wo)
    if shift is None:
        return emit_existing()
    _dispatch_device(
        P,
        emit_existing,
        lambda: _emit_scaled_prefill(P, slots, out, leading, rows, n, k, shift),
    )


def _dispatch_device(P, existing, portable, *, skip_portable=None):
    with P.new_chain() as native:
        existing()
    with P.new_chain() as fallback:
        portable()
    if skip_portable is not None and skip_portable.is_vid:
        with P.new_chain() as by_size:
            P.emit(
                IfNode(
                    cond=skip_portable, then_chain_idx=native, else_chain_idx=fallback
                )
            )
        fallback = by_size
    # Readers without a load-time binding take the original portable program.
    P.emit(
        IfNode(
            cond=IntOrVid.from_literal(1),
            then_chain_idx=native,
            else_chain_idx=fallback,
            use_device_nax=True,
        )
    )


def _fit_decode_weights(codes, scale, offset):
    """Fit a + b*q + c*(q&4) to each group's reconstructed BF16 weights."""
    metadata_shape = scale.shape
    codes = codes.reshape(-1, 128)
    scale = scale.reshape(-1)
    offset = offset.reshape(-1)
    gains = scale.new_empty((len(scale), 2))
    biases = scale.new_empty((len(scale),), dtype=torch.float32)
    # Bound temporary storage independently of the projection shape.
    for start in range(0, len(scale), 2048):
        groups = slice(start, start + 2048)
        packed = codes[groups]
        q = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
        w = (
            ((q.float() + offset[groups, None].float()) * scale[groups, None].float())
            .bfloat16()
            .float()
        )
        bit = (q & 4).float()
        q = q.float()
        mq, mb, mw = (v.mean(-1) for v in (q, bit, w))
        q -= mq[:, None]
        bit -= mb[:, None]
        w -= mw[:, None]
        # Orthogonalize the bit feature against the ordinary affine fit. A
        # redundant feature gets zero slope even for a constant code group.
        var = q.square().sum(-1).clamp_min(1e-6)
        slope = (q * w).sum(-1) / var
        projection = (q * bit).sum(-1) / var
        residual_bit = bit - projection[:, None] * q
        energy = residual_bit.square().sum(-1)
        correction = torch.where(
            energy > 1e-6, (residual_bit * w).sum(-1) / energy.clamp_min(1e-6), 0.0
        )
        gain = torch.stack((slope - projection * correction, correction), -1).half()
        if not torch.isfinite(gain).all():
            return None
        # Compare the stored slopes. A group can always keep its original
        # scale. For either choice the minimum-error intercept is the mean residual.
        a, d = gain.float().unbind(-1)
        fitted_error = (w - a[:, None] * q - d[:, None] * bit).square().sum(-1)
        affine_error = (w - scale[groups, None].float() * q).square().sum(-1)
        use_affine = affine_error <= fitted_error
        gain[:, 0] = torch.where(use_affine, scale[groups], gain[:, 0])
        gain[:, 1].masked_fill_(use_affine, 0.0)
        bias = mw - gain[:, 0].float() * mq - gain[:, 1].float() * mb
        if not torch.isfinite(bias).all():
            return None
        gains[groups], biases[groups] = gain, bias
    return gains.reshape(*metadata_shape, 2), biases.reshape(metadata_shape)


def _emit_decode(P, slots, out, leading, n, k, gains, biases):
    lit = IntOrVid.from_literal
    _, a = P.make_tmp_slot()
    _emit_kernel(
        P,
        "decode_activations",
        shaders.DECODE_ACTIVATIONS,
        shaders.ACTIVATION_HEADER,
        {"x": slots[0]},
        {"a": (a, torch.float32, [lit(k + k // 256)])},
        [lit(256), lit(1)],
        256,
        {"K": k},
    )
    _emit_kernel(
        P,
        "decode_bitwise_gemv",
        shaders.DECODE_GEMV,
        "#define PREPACKED_INT4 1\n" + shaders.HEADER,
        {
            "a": a,
            "codes": slots[1],
            "scales": slots[2],
            "offsets": slots[3],
            "gains": gains,
            "biases": biases,
        },
        {"out": (out, torch.bfloat16, [*leading, lit(n)])},
        [lit(4 * n), lit(1)],
        64,
        {"N": n, "K": k, "ET_MLX_ALLOW_AFFINE_DECODE": False},
    )


def _select_decode(P, slots, out, leading, rows, n, k, tensors, existing):
    lit = IntOrVid.from_literal
    multiple = emit_floordiv(P, rows, lit(2))
    if not multiple.is_vid and multiple.literal:
        return existing()
    (ck, codes), (sk, scale), (ok, offset) = tensors
    fit = _fit_decode_weights(codes, scale, offset)
    if fit is None:
        return existing()
    # Codes and both metadata tensors determine the fitted coefficients.
    key = f"{len(ck)}:{ck}{len(sk)}:{sk}{len(ok)}:{ok}_decode"
    gains = P.make_or_get_constant(key + "_gains", fit[0])
    biases = P.make_or_get_constant(key + "_biases", fit[1])

    _dispatch_device(
        P,
        existing,
        lambda: _emit_decode(P, slots, out, leading, n, k, gains, biases),
        skip_portable=multiple,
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
    # BF16 dots reverse the sign-bit flip when unpacking.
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
        tensors = tuple(P.get_placeholder_target_and_tensor(w) for w in weight_nodes)
        (code_key, original), (scale_key, ws), (offset_key, wo) = tensors
        slots = list(slots)
        slots[1] = P.make_or_get_constant(code_key + "_signed_int4", original ^ 0x88)
        slots[2] = P.make_or_get_constant(scale_key + "_group_major", ws.T.contiguous())
        for w, key in zip(weight_nodes[:2], (code_key, scale_key)):
            # A single FX consumer can use the same buffer for scale and offset.
            if key != offset_key and len(w.users) == 1:
                P.release_placeholder_tensor(w)

    def packed_linear():
        x_slot = slots[0]
        if raw:
            _, x_slot = P.make_tmp_slot()
            _emit_kernel(
                P,
                "activation_qdq",
                shaders.ACTIVATION_QDQ,
                shaders.ACTIVATION_HEADER,
                {"x": slots[0]},
                {"xq": (x_slot, torch.bfloat16, [*leading, lit(k)])},
                [lit(256), rows],
                256,
                {"K": k},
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
                    "offsets": slots[3],
                },
                {"out": (out, torch.bfloat16, [*leading, lit(n)])},
                [lit(grid_x), grid_y],
                threads,
                {"K": k, "N": n, "GS": group, **extra},
            )

        _dispatch_bf16_linear(P, rows, n, k, emit, small_only=prepacked)

    def prefill():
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

    def nonempty():
        if prepacked:
            emit_if_else(
                P,
                emit_floordiv(P, rows, lit(16)),
                lambda: _select_prefill(
                    P, slots, out, leading, rows, n, k, ws, wo, prefill
                ),
                lambda: _select_decode(
                    P, slots, out, leading, rows, n, k, tensors, packed_linear
                ),
            )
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
