# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
from itertools import chain
from typing import Callable, cast, Dict, Iterator, Set, Type

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_constant_placeholder_from_node,
    create_node,
    POW_LOG_POSITIVE_LOWER_BOUND_META,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.tosa_lowering_utils import set_rescale_args
from executorch.backends.transforms.fuse_elementwise_to_lut import (
    FusionRegion,
    QuantizedElementwiseToLUTPass,
)

from executorch.exir import ExportedProgram

from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload

from executorch.exir.pass_base import ExportPass
from torch.export.graph_signature import InputKind
from torch.fx.node import Node


class TableOps:
    """Helper class for finding the corresponding table operator for a given
    Node.
    """

    # Targets that follow a straigtforward one-to-one mapping to their table op
    unary_table_ops: Dict[EdgeOpOverload, Callable[[torch.Tensor], torch.Tensor]] = {
        exir_ops.edge.aten.ceil.default: torch.ceil,
        exir_ops.edge.aten.erf.default: torch.erf,
        exir_ops.edge.aten.exp.default: torch.exp,
        exir_ops.edge.aten.expm1.default: torch.expm1,
        exir_ops.edge.aten.erfinv.default: torch.erfinv,
        exir_ops.edge.aten.floor.default: torch.floor,
        exir_ops.edge.aten.log.default: torch.log,
        exir_ops.edge.aten.log1p.default: torch.log1p,
        exir_ops.edge.aten.log10.default: torch.log10,
        exir_ops.edge.aten.reciprocal.default: torch.reciprocal,
        exir_ops.edge.aten.rsqrt.default: torch.rsqrt,
        exir_ops.edge.aten.sigmoid.default: torch.sigmoid,
        exir_ops.edge.aten.cos.default: torch.cos,
        exir_ops.edge.aten.sin.default: torch.sin,
        exir_ops.edge.aten.tanh.default: torch.tanh,
        exir_ops.edge.aten.atan.default: torch.atan,
        exir_ops.edge.aten.atanh.default: torch.atanh,
        exir_ops.edge.aten.hardsigmoid.default: torch.nn.functional.hardsigmoid,
        exir_ops.edge.aten.hardswish.default: torch.nn.functional.hardswish,
        exir_ops.edge.aten.sinh.default: torch.sinh,
        exir_ops.edge.aten.acosh.default: torch.acosh,
        exir_ops.edge.aten.asin.default: torch.asin,
        exir_ops.edge.aten.asinh.default: torch.asinh,
        exir_ops.edge.aten.cosh.default: torch.cosh,
        exir_ops.edge.aten.acos.default: torch.acos,
        exir_ops.edge.aten.tan.default: torch.tan,
        exir_ops.edge.aten.silu.default: torch.nn.functional.silu,
        exir_ops.edge.aten.mish.default: torch.nn.functional.mish,
        exir_ops.edge.aten.round.default: torch.round,
    }

    # Targets that must be treated explicitly
    special_table_ops: Set[EdgeOpOverload] = {
        exir_ops.edge.aten.softplus.default,
        exir_ops.edge.aten.pow.Tensor_Scalar,
        exir_ops.edge.aten.gelu.default,
        exir_ops.edge.aten.elu.default,
        exir_ops.edge.aten.leaky_relu.default,
        exir_ops.edge.aten.remainder.Scalar,
    }

    def __init__(self, exported_program: ExportedProgram):
        self.exported_program = exported_program

    def __contains__(self, node: Node) -> bool:
        return (
            node.target in self.unary_table_ops or node.target in self.special_table_ops
        )

    def __getitem__(self, node: Node):
        target = cast(EdgeOpOverload, node.target)
        if target in self.unary_table_ops:
            return self.unary_table_ops[target]
        elif target in self.special_table_ops:
            match target:
                case exir_ops.edge.aten.softplus.default:
                    beta = cast(
                        float,
                        (
                            node.args[1]
                            if len(node.args) > 1
                            else node.kwargs.get("beta", 1)
                        ),
                    )
                    threshold = cast(
                        float,
                        (
                            node.args[2]
                            if len(node.args) > 2
                            else node.kwargs.get("threshold", 20)
                        ),
                    )
                    return lambda x: torch.nn.functional.softplus(
                        x, beta=beta, threshold=threshold
                    ).flatten()
                case exir_ops.edge.aten.pow.Tensor_Scalar:
                    # Exponent is a constant. Embed it into a lambda.
                    exp = cast(int, node.args[1])
                    return lambda x: torch.pow(x, exp).flatten()
                case exir_ops.edge.aten.gelu.default:
                    # If kwargs not present it is default "none"
                    approximate = cast(
                        str,
                        (
                            node.kwargs["approximate"]
                            if "approximate" in node.kwargs
                            else "none"
                        ),
                    )
                    return lambda x: torch.nn.functional.gelu(
                        x, approximate=approximate
                    ).flatten()
                case exir_ops.edge.aten.elu.default:
                    input_alpha = cast(float, node.meta["float_alpha"])
                    input_scale = cast(float, node.meta.get("float_input_scale", 1.0))
                    scale = cast(float, node.meta.get("float_scale", 1.0))
                    return lambda x: torch.ops.aten.elu.default(
                        x, input_alpha, scale, input_scale
                    ).flatten()
                case exir_ops.edge.aten.leaky_relu.default:
                    negative_slope = cast(
                        float,
                        (
                            node.args[1]
                            if len(node.args) > 1
                            else node.kwargs.get("negative_slope", 0.01)
                        ),
                    )
                    return lambda x: torch.nn.functional.leaky_relu(
                        x, negative_slope=negative_slope
                    ).flatten()
                case exir_ops.edge.aten.remainder.Scalar:
                    divisor = cast(float | int, node.args[1])
                    return lambda x: torch.remainder(x, divisor).flatten()
                case _:
                    # Op must be handled if it's inside self.special_ops
                    raise AssertionError("Unhandled table operation")
        else:
            raise KeyError(f"Table op for {target} does not exist")

    @staticmethod
    def included_ops() -> Iterator[EdgeOpOverload]:
        return chain(TableOps.unary_table_ops, TableOps.special_table_ops)


def _range_end_code(
    value: float, out_quantargs: QuantArgs, scale: float
) -> float | None:
    """Unrounded shifted output code at a range end, clamped to [qmin, qmax].

    The clamp also maps an infinite op value to the end of the output range, so
    only NaN leaves the end undefined.

    """
    if math.isnan(value):
        return None
    y_code = (
        value / out_quantargs.get_scale_per_tensor() + out_quantargs.get_zp_per_tensor()
    )
    return min(max(y_code, out_quantargs.qmin), out_quantargs.qmax) / scale


def _line_at(code: int, x0: int, v0: float, x1: int, v1: float) -> float:
    """The line through (x0, v0) and (x1, v1), evaluated at `code`."""
    if x0 == x1:
        return v1
    return v1 + (v1 - v0) * (code - x1) / (x1 - x0)


def _extend_edge_segments(
    in_quantargs: QuantArgs,
    out_quantargs: QuantArgs,
    codes: torch.Tensor,
    y: torch.Tensor,
    lut_values: torch.Tensor,
    rshift: int,
) -> None:
    """Set the entries at the knots just outside [qmin, qmax], in place.

    Valid inputs interpolate toward these entries, but the entries are not
    outputs themselves. After the in-range entries are shifted to int16, each
    outer entry is placed on the edge segment's line through the op's value at
    qmin or qmax, then clamped to int16 and TOSA's int16 step limit.

    """
    qmin, qmax = in_quantargs.qmin, in_quantargs.qmax
    lowest_knot = int(codes[0])
    highest_knot = int(codes[-1])
    shift_scale = float(1 << rshift)
    qmin_code = _range_end_code(float(y[0]), out_quantargs, shift_scale)
    qmax_code = _range_end_code(float(y[-1]), out_quantargs, shift_scale)
    if lowest_knot < qmin and qmax < lowest_knot + 128:
        # The whole range sits inside one segment, so both entries must lie on
        # the line through the op's values at qmin and qmax.
        v_min = qmin_code if qmin_code is not None else qmax_code
        v_max = qmax_code if qmax_code is not None else qmin_code
        if v_min is None or v_max is None:
            return
        raw_lo = _line_at(lowest_knot, qmax, v_max, qmin, v_min)
        raw_hi = _line_at(highest_knot, qmin, v_min, qmax, v_max)
        lo = min(max(round(raw_lo), -32768), 32767)
        hi = min(max(round(raw_hi), -32768), 32767)
        delta = min(max(hi - lo, -32768), 32767)
        lo = (lo + hi - delta) // 2
        lut_values[codes == lowest_knot] = lo
        lut_values[codes == highest_knot] = lo + delta
        return
    for knot, end, end_code, inner_step, min_delta, max_delta in (
        (lowest_knot, qmin, qmin_code, 128, -32767, 32768),
        (highest_knot, qmax, qmax_code, -128, -32768, 32767),
    ):
        if knot == end:
            continue
        inner = knot + inner_step
        neighbor = int(lut_values[(inner + 32768) // 128])
        raw = (
            float(neighbor)
            if end_code is None
            else _line_at(knot, inner, float(neighbor), end, end_code)
        )
        lo_bound = max(-32768, neighbor + min_delta)
        hi_bound = min(32767, neighbor + max_delta)
        lut_values[codes == knot] = min(max(round(raw), lo_bound), hi_bound)


class InsertTableOpsPass(QuantizedElementwiseToLUTPass, ArmPass):
    """Lower quantized pointwise regions to INT8 or INT16 TOSA TABLE.

    The late Arm pipeline exposes unary/clamp chains here; arithmetic and
    explicit Q/DQ have already been decomposed. The shared evaluator also
    supports those operators for earlier graphs such as the Cortex-M pipeline.

    """

    _passes_required_after: Set[Type[ExportPass]] = set()
    quantize_op = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
    dequantize_op = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
    floor_div = exir_ops.edge.aten.div.Tensor_mode

    arithmetic_ops = {
        exir_ops.edge.aten.add.Tensor,
        exir_ops.edge.aten.sub.Tensor,
        exir_ops.edge.aten.mul.Tensor,
        exir_ops.edge.aten.div.Tensor,
        exir_ops.edge.aten.clamp.default,
        exir_ops.edge.aten.minimum.default,
        exir_ops.edge.aten.maximum.default,
    }

    def __init__(self, exported_program: ExportedProgram) -> None:
        super().__init__(
            exported_program,
            exir_ops.backend.tosa.TABLE.default,
            {*TableOps.included_ops(), self.floor_div},
            self.arithmetic_ops,
            quantize_op=self.quantize_op,
            dequantize_op=self.dequantize_op,
            clamp_op=exir_ops.edge.aten.clamp.default,
            qparams_from_node=lambda node: QuantArgs.from_operator(
                node.target, node.args
            ),
            supported_dtypes=(
                torch.int8,
                torch.int16,
                torch.int32,
                torch.float32,
                torch.float64,
            ),
            quantized_dtypes=(
                (torch.int8, torch.int8),
                (torch.int16, torch.int16),
                (torch.int16, torch.int32),
            ),
        )
        self.table_ops = TableOps(exported_program)

    def _evaluate_node(self, node: Node, args: list, kwargs: dict) -> torch.Tensor:
        if node.target == self.floor_div:
            # DecomposeDivTensorModePass preserves table-eligible floor divisions.
            return torch.floor_divide(*args)
        if node in self.table_ops:
            if node.meta.get("input_qparams"):
                self._validate_pow_log_positive_lower_bound(
                    node, node.meta["input_qparams"][0]
                )
            return self.table_ops[node](args[0])
        return super()._evaluate_node(node, args, kwargs)

    @staticmethod
    def _validate_pow_log_positive_lower_bound(
        node: Node, input_qargs: QuantArgs
    ) -> None:
        """Reject POW-generated LOG when quantization destroys positivity.

        The POW decomposition proves positivity in the source floating-point
        graph before observers run. Once the LOG input qparams are available,
        verify that the proven lower bound is still strictly positive after the
        exact QDQ mapping used by the backend.

        """
        custom_meta = node.meta.get("custom", {})
        lower_bound = custom_meta.get(
            POW_LOG_POSITIVE_LOWER_BOUND_META,
            node.meta.get(POW_LOG_POSITIVE_LOWER_BOUND_META),
        )
        if lower_bound is None:
            return

        if isinstance(lower_bound, bool) or not isinstance(lower_bound, (int, float)):
            raise RuntimeError(
                "Invalid POW LOG positive lower-bound metadata: " f"{lower_bound!r}"
            )

        if input_qargs.per_channel:
            raise RuntimeError(
                "Tensor/Tensor POW LOG positivity validation requires "
                "per-tensor activation quantization."
            )

        lower_bound_tensor = torch.tensor([float(lower_bound)], dtype=torch.float32)
        quantized = input_qargs.quantize_value(lower_bound_tensor)
        dequantized = input_qargs.dequantize_value(quantized)

        if bool(torch.all(torch.isfinite(dequantized) & (dequantized > 0)).item()):
            return

        dequantized_lower_bound = float(dequantized.reshape(-1)[0].item())
        raise RuntimeError(
            "Unsafe Tensor/Tensor POW INT decomposition: the structurally "
            f"proven positive base lower bound {float(lower_bound)} becomes "
            f"{dequantized_lower_bound} after LOG input quantization "
            f"(scale={input_qargs.get_scale_per_tensor()}, "
            f"zero_point={input_qargs.get_zp_per_tensor()}). "
            "LOG requires a strictly positive input."
        )

    @staticmethod
    def _get_8bit_table_domain() -> torch.Tensor:
        """Return the canonical 8-bit TOSA TABLE input domain."""
        int8_info = torch.iinfo(torch.int8)
        # torch.arange excludes the end value, so use max + 1 to include 127.
        return torch.arange(
            int8_info.min,
            int8_info.max + 1,
            dtype=torch.int8,
        )

    def generate_8bit_table_values(
        self,
        torch_op: Callable[[torch.Tensor], torch.Tensor],
        in_quantargs: QuantArgs,
        out_quantargs: QuantArgs,
    ) -> tuple[torch.Tensor, int]:
        """Compute LUT values for a INT8 TOSA.TABLE.

        Also returns 0 since no shifting is required after 8bit table. The INT8
        table is a simple 256 value 1-1 LUT.

        """

        def f(x: torch.Tensor) -> torch.Tensor:
            x = in_quantargs.dequantize_value(x)
            x = torch_op(x)
            return out_quantargs.quantize_value(x)

        effective_codes = self._get_8bit_table_domain().clamp(
            in_quantargs.qmin, in_quantargs.qmax
        )
        return (f(effective_codes).to(dtype=torch.int8), 0)

    @staticmethod
    def generate_16_bit_table_values(
        torch_op: Callable[[torch.Tensor], torch.Tensor],
        in_quantargs: QuantArgs,
        out_quantargs: QuantArgs,
    ) -> tuple[torch.Tensor, int]:
        """Compute INT16 TOSA.TABLE entries and the post-table RESCALE shift.

        TOSA interpolates input code c between table[(c >> 7) + 256] and the
        next entry, returning a 23-bit (16.7) value; see
        https://github.com/arm/tosa-specification/blob/main/chapters/ewise_binary.adoc#table.
        Entry k is sampled at knot code 128 * k - 32768, shifted from the
        in-range int16 or int32 outputs to fit in int16, fitted at any outer
        knots to the edge segments through qmin and qmax, and step-limited so
        every adjacent difference fits in int16. Returns (lut_values,
        rescale_lshift), where rescale_lshift can be negative.

        """
        knots = torch.arange(-32768, 32769, 128, dtype=torch.int32)
        qmin, qmax = in_quantargs.qmin, in_quantargs.qmax
        lowest_knot = (qmin // 128) * 128
        highest_knot = ((qmax + 127) // 128) * 128
        codes = knots.clamp(lowest_knot, highest_knot)
        x = in_quantargs.dequantize_value(
            codes.clamp(qmin, qmax).to(dtype=in_quantargs.dtype)
        )
        y = torch_op(x)
        valid = ~torch.isnan(y)
        if bool(valid.all()):
            clean_y = y
        elif bool(valid.any()):
            valid_idx = torch.where(valid)[0]
            nearest = (torch.arange(len(y))[:, None] - valid_idx).abs().argmin(dim=1)
            clean_y = y[valid_idx[nearest]]
        else:
            clean_y = torch.zeros_like(y)
        lut_values = out_quantargs.quantize_value(clean_y)
        # Python extrema avoid INT32_MIN overflow; -32768 needs only 15 value bits.
        magnitude = max(int(lut_values.max()), -int(lut_values.min()) - 1, 0)
        rshift = max(magnitude.bit_length() - 15, 0)
        # The 7 fractional bits are equivalent to a lshift of 7, so subtract 7 from the lshift we do.
        rescale_lshift = rshift - 7
        lut_values = (lut_values >> rshift).to(dtype=torch.int16)
        _extend_edge_segments(in_quantargs, out_quantargs, codes, y, lut_values, rshift)
        steps = lut_values.to(torch.int32).diff()
        if int(steps.min()) < -32768 or int(steps.max()) > 32767:
            lut_values = lut_values >> 1
            rescale_lshift += 1
        return lut_values, rescale_lshift

    def generate_table_values(
        self,
        torch_op: Callable[[torch.Tensor], torch.Tensor],
        in_quantargs: QuantArgs,
        out_quantargs: QuantArgs,
    ) -> tuple[torch.Tensor, int]:
        match out_quantargs.dtype:
            case torch.int8:
                return self.generate_8bit_table_values(
                    torch_op, in_quantargs, out_quantargs
                )
            case torch.int16 | torch.int32:
                return self.generate_16_bit_table_values(
                    torch_op, in_quantargs, out_quantargs
                )
            case _:
                raise ValueError(
                    f"Unsupported output dtype for table: {out_quantargs.dtype}"
                )

    def _create_table_constant(
        self, sink: Node, name: str, table: torch.Tensor
    ) -> Node:
        return create_constant_placeholder_from_node(
            self.exported_program,
            sink.graph,
            name,
            InputKind.BUFFER,
            table,
            persistent_buffer=True,
            from_node=sink,
        )

    def _rescale_table(self, region: FusionRegion, sink: Node, lshift: int) -> None:
        input_qparams = sink.meta["input_qparams"]
        output_qparams = sink.meta["output_qparams"]
        with sink.graph.inserting_before(sink):
            table_op = create_node(
                sink.graph,
                cast(EdgeOpOverload, self.table_op),
                args=sink.args,
                from_node=sink,
                inherit_qparams=True,
            )
        table_op.meta["input_qparams"] = input_qparams
        table_op.meta["output_qparams"] = output_qparams
        table_op.meta["val"] = torch.empty_like(
            region.input_node.meta["val"], dtype=torch.int32
        )
        sink.target = exir_ops.backend.tosa.RESCALE.default
        set_rescale_args(sink, table_op, output_qparams[0].dtype, [2.0**lshift], 0, 0)
        sink.meta.pop("input_qparams")
        sink.meta.pop("output_qparams")
