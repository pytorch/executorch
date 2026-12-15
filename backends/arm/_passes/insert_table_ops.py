# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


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


class InsertTableOpsPass(QuantizedElementwiseToLUTPass, ArmPass):
    """Lower quantized pointwise regions to INT8 or INT16 TOSA TABLE.

    The late Arm pipeline exposes unary/clamp chains here; arithmetic and
    explicit Q/DQ have already been decomposed. The shared evaluator also
    supports those operators for earlier graphs such as the Cortex-M pipeline.

    """

    _passes_required_after: Set[Type[ExportPass]] = set()
    quantize_op = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
    dequantize_op = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default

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
            set(TableOps.included_ops()),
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
        """Compute LUT values for a INT16 TOSA.TABLE with 32 bit output.
        In practice the output is 23 bits that should be interpreted as 16 'whole' bits and 7 fractional bits, see
        the specification: https://github.com/arm/tosa-specification/blob/main/chapters/ewise_binary.adoc#table. This means that the output
        will interpreted as 2**7=128 times too large unless accounted for by rescaling down the table output.

        Quantization can be either int16 or int32 which means that the op output could be larger than the 23 bits from
        the TOSA.TABLE output. In that case, we need to rescale up the output.

        To handle this we need to:
        1) Make sure that our table values fit within 16 bits.
        2) Insert a rescale after the table to handle the x128 from the fractional bits and match the quantization.

        The function returns rescale_lshift which says how much to rescale after the table. This value can negative.
        """

        def f(x: torch.Tensor) -> torch.Tensor:
            int16_max = torch.iinfo(torch.int16).max
            has_full_int16_upper_range = (
                in_quantargs.dtype == torch.int16 and in_quantargs.qmax == int16_max
            )
            x = x.clamp(in_quantargs.qmin, in_quantargs.qmax).to(
                dtype=in_quantargs.dtype
            )
            # Dont use the 7 LSBs.
            x = in_quantargs.dequantize_value((x & ~0x7F))
            if has_full_int16_upper_range:
                # TOSA uses table[512] as the virtual right endpoint when
                # interpolating raw INT16 input codes [32640, 32767]. Evaluate
                # its real value at affine code 32768 without casting to int16.
                x[-1] = (
                    int16_max + 1 - in_quantargs.get_zp_per_tensor()
                ) * in_quantargs.get_scale_per_tensor()
            x = torch_op(x)
            return out_quantargs.quantize_value(x)

        lut_values = f(
            torch.linspace(
                start=in_quantargs.qmin,
                end=in_quantargs.qmax + 1,
                steps=513,
                # use torch.int32 to avoid overflow for end=in_quantargs.qmax + 1.
                dtype=torch.int32,
            )
        )
        # Python extrema avoid INT32_MIN overflow; -32768 needs only 15 value bits.
        magnitude = max(int(lut_values.max()), -int(lut_values.min()) - 1, 0)
        rshift = max(magnitude.bit_length() - 15, 0)
        # The 7 fractional bits are equivalent to a lshift of 7, so subtract 7 from the lshift we do.
        rescale_lshift = rshift - 7
        lut_values = lut_values >> rshift
        return lut_values.to(dtype=torch.int16), rescale_lshift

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
