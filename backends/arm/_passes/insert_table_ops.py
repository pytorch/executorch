# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from itertools import chain
from typing import Callable, cast, Dict, Iterator, Set, Type

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_node,
    POW_LOG_POSITIVE_LOWER_BOUND_META,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.tosa_lowering_utils import create_rescale_node
from executorch.backends.transforms.utils import create_constant_placeholder

from executorch.exir import ExportedProgram

from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload

from executorch.exir.pass_base import ExportPass, PassResult
from torch.export.graph_signature import InputKind
from torch.fx import GraphModule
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


class InsertTableOpsPass(ArmPass):
    """For ops in self.table_ops they need to be serialized as a TOSA TABLE.

    This pass replaces these edge ops with a tosa._table(input: Tensor,
    target_str: str) where target_str == str(node.target). When lowering the
    _table node target_str will be used to find the corresponding torch operator
    which will be used to produce the table values in operators/op_table.py.

    """

    _passes_required_after: Set[Type[ExportPass]] = set()

    def __init__(self, exported_program: ExportedProgram) -> None:
        super().__init__()
        self.exported_program = exported_program
        self.table_ops = TableOps(exported_program)

    def register_buffer(self, buffer_name: str, buffer: torch.Tensor) -> None:
        """Add buffer to self.exported_program.state_dict."""
        self.exported_program.state_dict[buffer_name] = buffer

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
        # Calculate how much we need to shift table values to fit in 16 signed bits
        # ceil(log2(max absolute table value)) + 1 bit for signedness - 16
        # Example:
        #       Max value in the table is 70 000. We want to fit it in 16 signed bits.
        #       70 000=0b10001000101110000 (17 digits) has ceil(log2(70 000)) = ceil(16.095) = 17 bits.
        #       If we shift it 17-16=1 bit, we do get 16 bits (0b1000100010111000),
        #       but due to signedness this is a negative number! So we need to shift it one more bit.
        # Note: for out_quantargs.dtype=torch.int16, rshift == 0 and rescale_lshift = -7.
        rshift = int(torch.ceil(torch.log2(lut_values.abs().max()))) + 1 - 16
        # When the table values use fewer than 16 bits (e.g. a sigmoid output
        # quantized with a small scale, so the max table value is well below
        # 2**15), the formula above yields a negative rshift. The values already
        # fit in signed int16, and a negative right-shift is undefined (on host it
        # masks the shift count and zeroes the table, giving a degenerate
        # step-function LUT on device). Clamp to 0 so no shift is applied; this is
        # the documented int16 case (rshift == 0, rescale_lshift == -7) and keeps
        # rescale_lshift consistent with the shift actually performed below.
        rshift = max(rshift, 0)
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

    # Input pre-scales (powers of two) for the multi-table INT16 reciprocal.
    # 2**7 puts every integer |x| < 256 on a table knot (exact); the steps of 3-4
    # bits keep each coarser table at <= 1/16 relative segment width where it is used.
    _INT16_RECIPROCAL_SHIFTS = (0, 3, 7)

    def _int16_reciprocal_table(
        self,
        in_quantargs: QuantArgs,
        out_quantargs: QuantArgs,
        shift: int,
        valid_from: int,
    ) -> tuple[torch.Tensor, int]:
        """Reciprocal table for input codes pre-scaled by 2**shift.

        Knots outside the range where this table is accurate are set to the
        largest table value. 1/x is convex for x > 0, so linear interpolation
        between knots never undershoots, and a knot set to the maximum only
        raises the result. The caller takes the elementwise minimum over all
        tables, which then selects the table that is accurate for each input.
        """
        scaled = in_quantargs._replace(
            scale=in_quantargs.get_scale_per_tensor() / (1 << shift)
        )
        values, lshift = self.generate_16_bit_table_values(
            torch.reciprocal, scaled, out_quantargs
        )
        # TOSA indexes the table with (code + 32768) >> 7, so knot i covers the
        # input code -32768 + 128 * i regardless of the quantized qmin.
        knot = torch.arange(513)
        code = -32768 + 128 * knot
        poison = (code >= 0) & (code < valid_from)
        if shift > 0:
            # Saturated pre-scale: the last segment no longer maps to x * 2**shift.
            poison |= knot >= 511
        values = values.clone()
        values[poison] = torch.iinfo(torch.int16).max
        return values, lshift

    def _insert_int16_reciprocal(
        self,
        graph_module: GraphModule,
        node: Node,
        input_qparams: dict,
        output_qparams: dict,
    ) -> bool:
        """Lower INT16 reciprocal as min over several pre-scaled tables.

        A single 513-entry INT16 TABLE interpolates linearly over 128 input codes.
        For reciprocal the segment [0, 128) runs from the saturated value at x = 0,
        so inputs 1..127 are overestimated (e.g. input code 20 gives ~12x the
        correct value).
        Here |x| is looked up in tables whose inputs are pre-scaled by
        2**shift (RESCALE, saturating), each table is only used where it is
        accurate (see _int16_reciprocal_table), and the sign is restored at the
        end. Returns False (caller falls back to one table) when not applicable.
        """
        if node.target != exir_ops.edge.aten.reciprocal.default:
            return False
        in_q, out_q = input_qparams[0], output_qparams[0]
        if in_q.dtype != torch.int16 or in_q.per_channel or out_q.per_channel:
            return False
        if in_q.get_zp_per_tensor() != 0 or in_q.qmin < -32768 or in_q.qmax != 32767:
            return False

        shifts = self._INT16_RECIPROCAL_SHIFTS
        tables = []
        for i, shift in enumerate(shifts):
            # Valid from half of the saturation point of the next finer table.
            valid_from = (16384 >> shifts[i + 1]) << shift if i + 1 < len(shifts) else 0
            tables.append(self._int16_reciprocal_table(in_q, out_q, shift, valid_from))
        lshift = tables[0][1]
        if any(t[1] != lshift for t in tables):
            return False

        graph = graph_module.graph
        x = node.args[0]
        rank = len(x.meta["val"].shape)  # type: ignore[union-attr]
        with graph.inserting_before(list(graph.nodes)[0]):
            # b_ prefix is important to be recognized as a constant in RemovePermutesAroundElementwiseOps
            buffers = [
                create_constant_placeholder(
                    exp_program=self.exported_program,
                    graph=graph,
                    kind=InputKind.BUFFER,
                    name=f"b_{node.name}_table_constant_s{shift}",
                    data=values,
                    persistent_buffer=True,
                )
                for shift, (values, _) in zip(shifts, tables)
            ]
            zero = create_constant_placeholder(
                exp_program=self.exported_program,
                graph=graph,
                kind=InputKind.BUFFER,
                name=f"b_{node.name}_zero",
                data=torch.zeros([1] * rank, dtype=torch.int32),
                persistent_buffer=True,
            )

        def op(target, *args):
            new = create_node(graph, target, args=args, from_node=node)
            new.meta["val"] = target(*(a.meta["val"] for a in args))
            return new

        def rescale(src, dtype, scale):
            return create_rescale_node(
                graph=graph, args=(src, dtype, [scale], 0, 0), from_node=node
            )

        with graph.inserting_before(node):
            x32 = rescale(x, torch.int32, 1.0)
            abs16 = rescale(op(exir_ops.edge.aten.abs.default, x32), torch.int16, 1.0)
            result = None
            for shift, buffer in zip(shifts, buffers):
                lookup_in = (
                    abs16
                    if shift == 0
                    else rescale(abs16, torch.int16, float(1 << shift))
                )
                table = create_node(
                    graph=graph,
                    op_target=exir_ops.backend.tosa.TABLE.default,
                    args=(lookup_in, buffer),
                    from_node=node,
                    inherit_qparams=True,
                )
                table.meta["val"] = exir_ops.backend.tosa.TABLE.default(
                    lookup_in.meta["val"], buffer.meta["val"]
                )
                result = (
                    table
                    if result is None
                    else op(exir_ops.edge.aten.minimum.default, result, table)
                )
            assert result is not None
            output_node = op(
                exir_ops.edge.aten.where.self,
                op(exir_ops.edge.aten.ge.Tensor, x32, zero),
                result,
                op(exir_ops.edge.aten.neg.default, result),
            )
            if lshift != 0:
                output_node = rescale(output_node, out_q.dtype, 2.0**lshift)
            node.replace_all_uses_with(output_node)
        graph.erase_node(node)
        return True

    def call(self, graph_module: GraphModule) -> PassResult:
        modified = False
        for node in graph_module.graph.nodes:
            if node.op != "call_function" or node not in self.table_ops:
                continue
            input_qparams = node.meta.get("input_qparams", {})
            output_qparams = node.meta.get("output_qparams", {})
            if len(input_qparams) == 0 or len(output_qparams) == 0:
                # We only want to replace the node if it's quantized
                continue
            # Create table node
            insert_pos = list(node.graph.nodes)[0]
            with graph_module.graph.inserting_before(insert_pos):
                # Expect exactly one quantization parameter for input and output
                if len(input_qparams) != 1:
                    raise ValueError(
                        f"InsertTableOpsPass expected exactly one input quantization parameter, "
                        f"got {len(input_qparams)} for node {node.name}"
                    )
                if len(output_qparams) != 1:
                    raise ValueError(
                        f"InsertTableOpsPass expected exactly one output quantization parameter, "
                        f"got {len(output_qparams)} for node {node.name}"
                    )

            if self._insert_int16_reciprocal(
                graph_module, node, input_qparams, output_qparams
            ):
                modified = True
                continue

            with graph_module.graph.inserting_before(insert_pos):
                # Generate table buffer and how much to lshift the table output.
                input_qargs = input_qparams[0]
                self._validate_pow_log_positive_lower_bound(node, input_qargs)
                buffer, lshift = self.generate_table_values(
                    torch_op=self.table_ops[node],
                    in_quantargs=input_qargs,
                    out_quantargs=output_qparams[0],
                )
                # Register buffer in self.exported_program.state_dict
                # b_ prefix is important to be recognized as a constant in RemovePermutesAroundElementwiseOps
                const_table_node = create_constant_placeholder(
                    exp_program=self.exported_program,
                    graph=node.graph,
                    kind=InputKind.BUFFER,
                    name="b_" + node.name + "_table_constant",
                    data=buffer,
                    persistent_buffer=True,
                )

            # Create table node
            with graph_module.graph.inserting_before(node):
                table_op_node = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.backend.tosa.TABLE.default,
                    args=(node.args[0], const_table_node),
                    from_node=node,
                    inherit_qparams=True,
                )
                table_op_node.meta["val"] = exir_ops.backend.tosa.TABLE.default(
                    node.args[0].meta["val"], const_table_node.meta["val"]
                )
                output_node = table_op_node

                if lshift != 0:
                    scale = 2.0**lshift
                    rescale_node = create_rescale_node(
                        graph=graph_module.graph,
                        args=(table_op_node, output_qparams[0].dtype, [scale], 0, 0),
                        from_node=node,
                    )
                    output_node = rescale_node

                node.replace_all_uses_with(output_node)
            graph_module.graph.erase_node(node)
            modified = True

        if modified:
            # retrace the graph to update the fake tensor types
            graph_module = super().call(graph_module).graph_module

            graph_module.recompile()
        return PassResult(graph_module, modified)
