# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Set, Type

import torch
from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import create_node
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm._passes.tosa_lowering_utils import create_rescale_node
from executorch.backends.transforms.utils import create_constant_placeholder
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.export.graph_signature import InputKind
from torch.fx import GraphModule
from torch.fx.node import Node


class LowerInt16ReciprocalPass(ArmOpTargetedPass):
    """Lower quantized int16 reciprocal via range reduction instead of a full
    LUT.

    The generic int16 TOSA TABLE interpolates linearly over 128 input codes.
    For reciprocal the first segment starts at the saturated value for x = 0,
    so small inputs are overestimated, and segments that cross the input code
    where the output saturates undershoot.

    This pass computes ``K / q`` (``K = 1 / (s_in * s_out)``, ``q`` the input
    code) as follows:

    - Take ``|q|`` and clamp it to ``[q_lo, qmax]``. ``q_lo`` is the largest
      code whose reference output already saturates, so the clamp does not
      change any result and keeps saturation out of the table.
    - Normalize ``|q|`` into ``[16384, 32767]`` with a left shift by
      ``CLZ(|q|) - 17`` and look up a TABLE that covers that range only.
    - Apply the scale with a RESCALE, undo the normalization with a left shift
      and RESCALE to the output.
    - Restore the sign.

    The result is within 1 LSB of ``round(K / q)`` for every input code. Only
    ops that the rsqrt lowering already uses on Ethos-U55 are emitted
    (CAST, CLZ, TABLE, MUL, ADD, CLAMP, LOGICAL_LEFT_SHIFT, RESCALE).

    """

    _passes_required_after: Set[Type[ExportPass]] = set()

    _RECIPROCAL = exir_ops.edge.aten.reciprocal.default
    target_ops = (_RECIPROCAL,)
    _CAST = exir_ops.backend.tosa.CAST.default
    _CLZ = exir_ops.backend.tosa.CLZ.default
    _CLAMP = exir_ops.backend.tosa.CLAMP.default
    _ADD = exir_ops.backend.tosa.ADD.default
    _MUL = exir_ops.backend.tosa.MUL.default
    _LOGICAL_LEFT_SHIFT = exir_ops.backend.tosa.LOGICAL_LEFT_SHIFT.default
    _TABLE = exir_ops.backend.tosa.TABLE.default

    # The TABLE holds round(TABLE_NUMERATOR / n) for n in [16384, 32767].
    # 32766 * 2**14 keeps every entry inside int16 (2**29 gives 32768 at
    # n = 16384) and keeps 32767 times the relative TABLE error below one
    # count, so the output stays within one count for any scale.
    TABLE_NUMERATOR = 32766 * 2**14
    # Fractional bits kept between the two RESCALEs. With q >= q_lo the
    # shifted value stays below 2 * qmax * 2**14 < 2**31.
    INTERMEDIATE_BITS = 14

    def __init__(
        self,
        exported_program: ExportedProgram,
    ) -> None:
        super().__init__()
        self.exported_program = exported_program

    @staticmethod
    def _is_supported_qargs(
        input_qargs: QuantArgs,
        output_qargs: QuantArgs,
    ) -> bool:
        if input_qargs.per_channel or output_qargs.per_channel:
            return False
        if input_qargs.dtype != torch.int16 or output_qargs.dtype != torch.int16:
            return False
        if input_qargs.get_zp_per_tensor() != 0:
            return False
        if output_qargs.get_zp_per_tensor() != 0:
            return False
        if input_qargs.qmin != -32767 or input_qargs.qmax != 32767:
            return False
        if output_qargs.qmin != -32767 or output_qargs.qmax != 32767:
            return False
        return True

    @staticmethod
    def lowering_constants(
        input_qargs: QuantArgs, output_qargs: QuantArgs
    ) -> tuple[float, int]:
        """Return ``K = 1 / (s_in * s_out)`` and the lower clamp ``q_lo``.

        ``q_lo`` is the largest input code whose output saturates (at least
        1). If every non-zero input saturates, K is reduced to the smallest
        value with the same results, which keeps the intermediate values in
        int32.

        """
        k = 1.0 / (
            input_qargs.get_scale_per_tensor() * output_qargs.get_scale_per_tensor()
        )
        k = min(k, float(output_qargs.qmax * input_qargs.qmax))
        q_lo = max(1, math.floor(k / output_qargs.qmax))
        return k, q_lo

    @classmethod
    def generate_reciprocal_table(cls) -> torch.Tensor:
        """Represent TABLE_NUMERATOR / n for the normalized domain [16384,
        32767].

        Knots below 16384 are never read and repeat the first value.

        """
        codes = torch.arange(-32768, 32769, 128, dtype=torch.float64)
        values = torch.round(cls.TABLE_NUMERATOR / codes.clamp_min(16384))
        return values.clamp_max(32767).to(dtype=torch.int16)

    @staticmethod
    def generate_clz_shift_table() -> torch.Tensor:
        """Map CLZ of a positive int16 value (17..31) to the normalizing left
        shift clz - 17."""
        shift_table = torch.zeros(256, dtype=torch.int8)
        for clz in range(17, 32):
            shift_table[clz + 128] = clz - 17
        return shift_table

    @staticmethod
    def generate_clz_sign_table(zero_value: int) -> torch.Tensor:
        """Map CLZ of a signed int32 value to its sign.

        CLZ is 0 for negative values, 17..31 for positive int16 values and
        32 for zero. ``zero_value`` is the factor used for zero.

        """
        sign_table = torch.zeros(256, dtype=torch.int8)
        sign_table[0 + 128] = -1
        for clz in range(17, 32):
            sign_table[clz + 128] = 1
        sign_table[32 + 128] = zero_value
        return sign_table

    @staticmethod
    def generate_clz_zero_mask_table() -> torch.Tensor:
        """Map CLZ of a signed int32 value to 1 for zero and 0 otherwise."""
        zero_mask_table = torch.zeros(256, dtype=torch.int8)
        zero_mask_table[32 + 128] = 1
        return zero_mask_table

    def _create_constant(
        self,
        graph: torch.fx.Graph,
        insert_pos: Node,
        node_name: str,
        suffix: str,
        value: torch.Tensor,
    ) -> Node:
        with graph.inserting_before(insert_pos):
            return create_constant_placeholder(
                exp_program=self.exported_program,
                graph=graph,
                kind=InputKind.BUFFER,
                name=f"b_{node_name}_{suffix}",
                data=value,
                persistent_buffer=True,
            )

    def _op(self, graph: torch.fx.Graph, target, args: tuple, node: Node) -> Node:
        return create_node(graph, target, args=args, from_node=node)

    def call(self, graph_module: GraphModule) -> PassResult:
        modified = False
        graph = graph_module.graph
        insert_pos = list(graph.nodes)[0]

        for node in list(graph.nodes):
            if node.op != "call_function" or node.target != self._RECIPROCAL:
                continue

            input_qparams = node.meta.get("input_qparams", {})
            output_qparams = node.meta.get("output_qparams", {})
            if len(input_qparams) != 1 or len(output_qparams) != 1:
                continue

            input_qargs = input_qparams[0]
            output_qargs = output_qparams[0]
            if not self._is_supported_qargs(input_qargs, output_qargs):
                continue

            k, q_lo = self.lowering_constants(input_qargs, output_qargs)
            qmax_out = output_qargs.qmax
            # For K >= qmax the clamp to q_lo already saturates x == 0.
            zero_needs_mask = k < qmax_out
            source = node.args[0]
            assert isinstance(source, Node)

            name = node.name
            table_const = self._create_constant(
                graph,
                insert_pos,
                name,
                "reciprocal_table_constant",
                self.generate_reciprocal_table(),
            )
            shift_table_const = self._create_constant(
                graph,
                insert_pos,
                name,
                "clz_shift_table_constant",
                self.generate_clz_shift_table(),
            )
            sign_table_const = self._create_constant(
                graph,
                insert_pos,
                name,
                "clz_sign_table_constant",
                self.generate_clz_sign_table(0 if zero_needs_mask else 1),
            )
            zero_mask_table_const: Node | None = None
            qmax_out_const: Node | None = None
            if zero_needs_mask:
                zero_mask_table_const = self._create_constant(
                    graph,
                    insert_pos,
                    name,
                    "clz_zero_mask_table_constant",
                    self.generate_clz_zero_mask_table(),
                )
                qmax_out_const = self._create_constant(
                    graph,
                    insert_pos,
                    name,
                    "qmax_output_i32",
                    torch.tensor(qmax_out, dtype=torch.int32),
                )

            with graph.inserting_before(node):
                # The producer can emit -32768, one code below qmin. Its
                # magnitude would not fit in int16, so clamp first.
                source = self._op(
                    graph,
                    self._CLAMP,
                    (source, input_qargs.qmin, input_qargs.qmax),
                    node,
                )
                x_i32 = self._op(graph, self._CAST, (source, torch.int32), node)
                # CLZ of a signed int32: 0 if negative, 32 if zero.
                sign_clz = self._op(graph, self._CLZ, (x_i32,), node)
                sign_clz_i8 = self._op(graph, self._CAST, (sign_clz, torch.int8), node)
                sign_i8 = self._op(
                    graph, self._TABLE, (sign_clz_i8, sign_table_const), node
                )
                sign = self._op(graph, self._CAST, (sign_i8, torch.int32), node)
                # |x|; zero stays 0 here and is clamped below.
                abs_x = self._op(graph, self._MUL, (x_i32, sign, 0), node)
                abs_x_i16 = self._op(graph, self._CAST, (abs_x, torch.int16), node)
                # Inputs below q_lo saturate in the reference, so clamping
                # them does not change the result.
                x_pos_i16 = self._op(
                    graph,
                    self._CLAMP,
                    (abs_x_i16, q_lo, input_qargs.qmax),
                    node,
                )
                x_pos = self._op(graph, self._CAST, (x_pos_i16, torch.int32), node)
                clz = self._op(graph, self._CLZ, (x_pos,), node)
                clz_i8 = self._op(graph, self._CAST, (clz, torch.int8), node)
                shift_i8 = self._op(
                    graph, self._TABLE, (clz_i8, shift_table_const), node
                )
                shift = self._op(graph, self._CAST, (shift_i8, torch.int32), node)
                # Normalize into [16384, 32767] before the table lookup.
                normalized = self._op(
                    graph, self._LOGICAL_LEFT_SHIFT, (x_pos, shift), node
                )
                normalized_i16 = self._op(
                    graph, self._CAST, (normalized, torch.int16), node
                )
                # TABLE output is 2**7 * TABLE_NUMERATOR / n (int32).
                table = self._op(
                    graph, self._TABLE, (normalized_i16, table_const), node
                )
                table.meta["val"] = node.meta["val"].to(dtype=torch.int32)
                # K * 2**INTERMEDIATE_BITS / n
                scaled = create_rescale_node(
                    graph,
                    args=(
                        table,
                        torch.int32,
                        [
                            k
                            * 2.0**self.INTERMEDIATE_BITS
                            / (2**7 * self.TABLE_NUMERATOR)
                        ],
                        0,
                        0,
                    ),
                    from_node=node,
                )
                # Undo the normalization: K * 2**INTERMEDIATE_BITS / |x|.
                unnormalized = self._op(
                    graph, self._LOGICAL_LEFT_SHIFT, (scaled, shift), node
                )
                unnormalized.meta["val"] = node.meta["val"].to(dtype=torch.int32)
                output_node = create_rescale_node(
                    graph,
                    args=(
                        unnormalized,
                        torch.int16,
                        [2.0**-self.INTERMEDIATE_BITS],
                        0,
                        0,
                    ),
                    from_node=node,
                )
                output_i32 = self._op(
                    graph, self._CAST, (output_node, torch.int32), node
                )
                output_i32 = self._op(graph, self._MUL, (output_i32, sign, 0), node)
                if zero_needs_mask:
                    # 1 / 0 saturates to qmax; sign is 0 for zero above.
                    assert zero_mask_table_const is not None
                    assert qmax_out_const is not None
                    zero_mask_i8 = self._op(
                        graph,
                        self._TABLE,
                        (sign_clz_i8, zero_mask_table_const),
                        node,
                    )
                    zero_mask = self._op(
                        graph, self._CAST, (zero_mask_i8, torch.int32), node
                    )
                    saturated_zero = self._op(
                        graph, self._MUL, (qmax_out_const, zero_mask, 0), node
                    )
                    output_i32 = self._op(
                        graph, self._ADD, (output_i32, saturated_zero), node
                    )
                output_node = self._op(
                    graph, self._CAST, (output_i32, torch.int16), node
                )

                node.replace_all_uses_with(output_node)

            graph.erase_node(node)
            modified = True

        if modified:
            graph.eliminate_dead_code()
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module
        return PassResult(graph_module, modified)
