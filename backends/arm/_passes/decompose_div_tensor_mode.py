# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
from functools import partial
from typing import cast, Literal, Set, Type

import torch
from executorch.backends.arm._passes.arm_pass import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import (
    _get_aten_target,
    create_node,
    get_compute_dtype,
    get_constant_tensor,
    get_first_fake_tensor,
)
from executorch.backends.arm._passes.decompose_div_pass import DecomposeDivPass
from executorch.backends.arm._passes.integer_bounds import get_int32_bounds
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.tosa.specification import (
    get_context_spec,
    TosaSpecification,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes.constant_prop_pass import _nodes_written_in_place
from torch._subclasses.fake_tensor import FakeTensor, unset_fake_temporarily
from torch.export import ExportedProgram
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import map_arg
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

RoundingMode = Literal["trunc", "floor"]


class DecomposeDivTensorModePass(ArmOpTargetedPass):
    """Lower rounded division to arithmetic or preserve it for INT8 tables."""

    _passes_required_after: Set[Type[ExportPass]] = {DecomposeDivPass}
    target_ops = (exir_ops.edge.aten.div.Tensor_mode, torch.ops.aten.div.Tensor_mode)
    check_allowed_to_transform = True

    def __init__(
        self,
        tfa_pass: bool = False,
        *,
        exported_program: ExportedProgram | None = None,
    ) -> None:
        super().__init__(tfa_pass=tfa_pass)
        self.exported_program = exported_program

    @staticmethod
    def _emit(op, args, kwargs, source):
        node = create_node(
            source.graph,
            op,
            args=args,
            kwargs=kwargs,
            from_node=source,
            inherit_qparams=True,
        )

        def value(arg: torch.fx.Node):
            return arg.meta["val"]

        node.meta["val"] = op(*map_arg(args, value), **map_arg(kwargs, value))
        node.meta["tensor_meta"] = None
        return node

    def _is_integer_tensor(self, arg) -> bool:
        if isinstance(arg, torch.fx.Node):
            return arg.meta["val"].dtype in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }
        return isinstance(arg, int)

    def _cast(self, aten, arg, dtype: torch.dtype, source):
        if isinstance(arg, (int, float)):
            return float(arg) if dtype.is_floating_point else int(arg)
        if isinstance(arg, torch.fx.Node) and arg.meta["val"].dtype == dtype:
            return arg
        cast_op = (
            torch.ops.aten.to.dtype
            if aten is torch.ops.aten
            else exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        )
        return self._emit(cast_op, (arg,), {"dtype": dtype}, source)

    def _full(self, aten, value, dtype: torch.dtype, source):
        return self._emit(
            aten.full.default,
            args=((1,) * len(source.meta["val"].size()), value),
            kwargs={"dtype": dtype, "device": source.meta["val"].device},
            source=source,
        )

    def _correct_intdiv_floor(
        self, aten, numerator, denominator, trunced_quotient, source
    ):
        # Subtract one for a negative quotient with a nonzero remainder, even
        # when INTDIV itself returns zero.
        emit = partial(self._emit, kwargs={}, source=source)
        product = emit(aten.mul.Tensor, (trunced_quotient, denominator))
        remainder = emit(aten.sub.Tensor, (numerator, product))
        zero = self._full(aten, 0, torch.int32, source)
        remainder_is_zero = emit(aten.eq.Tensor, (remainder, zero))
        remainder_is_nonzero = emit(aten.logical_not.default, (remainder_is_zero,))
        a_is_negative = emit(aten.gt.Tensor, (zero, numerator))
        b_is_negative = emit(aten.gt.Tensor, (zero, denominator))
        signs_differ = emit(aten.logical_xor.default, (a_is_negative, b_is_negative))
        needs_correction = emit(
            aten.logical_and.default, (remainder_is_nonzero, signs_differ)
        )
        correction = self._cast(aten, needs_correction, torch.int32, source)
        return emit(aten.sub.Tensor, (trunced_quotient, correction))

    def _call_integer_div(self, aten, a, b, rounding_mode: RoundingMode, source):
        a_int32 = self._cast(aten, a, torch.int32, source)
        b_int32 = self._cast(aten, b, torch.int32, source)
        intdiv = self._emit(
            exir_ops.backend.tosa.INTDIV.default, (a_int32, b_int32), {}, source
        )
        if rounding_mode == "floor" and not self._floor_matches_trunc(a_int32, b_int32):
            intdiv = self._correct_intdiv_floor(aten, a_int32, b_int32, intdiv, source)

        output_dtype = source.meta["val"].dtype
        return self._cast(aten, intdiv, output_dtype, source)

    def _floor_matches_trunc(
        self, numerator: torch.fx.Node | int, denominator: torch.fx.Node | int
    ) -> bool:
        b_min, b_max = get_int32_bounds(denominator, self.exported_program)
        # Dividing by one is exact for every int32 numerator.
        if b_min == b_max == 1:
            return True
        a_min, a_max = get_int32_bounds(numerator, self.exported_program)
        # INT32_MIN divided by -1 has no representable int32 quotient.
        if a_min == torch.iinfo(torch.int32).min and b_min <= -1 <= b_max:
            return False
        return (
            # A nonnegative quotient rounds the same way toward zero and down.
            (a_min >= 0 and b_min > 0)
            or (a_max <= 0 and b_max < 0)
            # A zero remainder makes either rounding mode exact.
            or (a_min == a_max and b_min == b_max != 0 and a_min % b_min == 0)
        )

    def _call_fp_div(self, aten, a, b, rounding_mode: RoundingMode | None, source):
        if (
            self.is_tfa_pass
            and rounding_mode == "floor"
            and isinstance(a, (int, float))
        ):
            a = self._full(aten, a, source.meta["val"].dtype, source)
        emit = partial(self._emit, kwargs={}, source=source)
        q = emit(aten.div.Tensor, (a, b))

        match rounding_mode:
            case None:
                return q
            case "floor":
                return emit(aten.floor.default, (q,))
            case "trunc":
                zero = self._full(aten, 0.0, torch.float32, source)
                is_neg = emit(aten.gt.Tensor, (zero, q))
                ceilq = emit(aten.ceil.default, (q,))
                floorq = emit(aten.floor.default, (q,))
                return emit(aten.where.self, (is_neg, ceilq, floorq))

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        modified = False
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            candidates = [
                node
                for node in module.graph.nodes
                if node.op == "call_function"
                and node.target in self.target_ops
                and self.allowed_to_transform(node.meta)
            ]
            if not candidates:
                continue

            spec = get_context_spec()
            table_candidates = (
                [
                    node
                    for node in candidates
                    if get_arg(node, "rounding_mode", object) == "floor"
                ]
                if spec.support_integer()
                else []
            )
            tables = {}
            if table_candidates:
                # Check aliases before rewriting any of the producers.
                written = _nodes_written_in_place(module)
                get_constant_operand = (
                    _get_annotated_floor_div_constant
                    if self.is_tfa_pass
                    else self._get_quantized_floor_div_constant
                )
                tables = {
                    node: get_constant_operand(node, written)
                    for node in table_candidates
                }

            module_modified = False
            for node in candidates:
                module_modified |= self._rewrite_division(node, spec, tables.get(node))

            if module_modified:
                module.graph.eliminate_dead_code()
                module.recompile()
                modified = True
        return PassResult(graph_module, modified)

    def _get_quantized_floor_div_constant(
        self, node: torch.fx.Node, written: set[torch.fx.Node]
    ) -> tuple[int, float] | None:
        input_qparams = node.meta.get("input_qparams", {})
        output_qparams = node.meta.get("output_qparams", {})
        if set(input_qparams) != {0, 1} or set(output_qparams) != {0}:
            return None
        if any(
            qargs.dtype != torch.int8 or qargs.per_channel
            for qargs in (*input_qparams.values(), output_qparams[0])
        ):
            return None
        return _get_floor_div_constant(
            node, written, self.exported_program, input_qparams
        )

    def _rewrite_division(
        self,
        node: torch.fx.Node,
        spec: TosaSpecification,
        constant: tuple[int, float] | None,
    ) -> bool:
        mode: object = get_arg(node, "rounding_mode")
        if mode not in ("floor", "trunc", None):
            raise RuntimeError(f"Unsupported division rounding mode: {mode!r}")
        rounding_mode = cast(RoundingMode | None, mode)
        a, b = node.args[:2]
        a_is_int = self._is_integer_tensor(a)
        b_is_int = self._is_integer_tensor(b)
        integer_division = (
            rounding_mode is not None
            and a_is_int
            and b_is_int
            and (rounding_mode == "trunc" or spec.support_integer())
            and not spec.is_U55_subset
        )
        if self.is_tfa_pass and integer_division:
            return False

        output = get_first_fake_tensor(node)
        if not isinstance(output, FakeTensor):
            raise TypeError(
                f"Expected FakeTensor output for {node}, got {type(output).__name__}"
            )
        aten = (
            torch.ops.aten
            if node.target == torch.ops.aten.div.Tensor_mode
            else exir_ops.edge.aten
        )
        with node.graph.inserting_before(node), output.fake_mode:
            if constant is not None:
                index, value = constant
                args = list(node.args)
                if self.is_tfa_pass:
                    # Q/DQ folding updates the dtype of full but keeps its fill value.
                    args[index] = self._full(aten, value, torch.float32, node)
                    node.args = tuple(args)
                else:
                    args[index] = value
                    node.args = tuple(args[:2])
                    node.meta["input_qparams"] = {
                        1 - index: node.meta["input_qparams"][1 - index]
                    }
                    # The int8 div is a placeholder for table lowering.
                    node.meta["val"] = torch.empty_like(output, dtype=torch.int8)
                    node.meta["tensor_meta"] = None
                return True

            if integer_division:
                assert rounding_mode is not None
                result = self._call_integer_div(aten, a, b, rounding_mode, node)
            else:
                if a_is_int:
                    a = self._cast(aten, a, torch.float32, node)
                if b_is_int:
                    b = self._cast(aten, b, torch.float32, node)
                result = self._call_fp_div(aten, a, b, rounding_mode, node)
                result = self._cast(aten, result, output.dtype, node)
            node.replace_all_uses_with(result)
            node.graph.erase_node(node)
        return True


def _get_floor_div_constant(
    node: torch.fx.Node,
    written: set[torch.fx.Node],
    exported_program: ExportedProgram | None = None,
    input_qparams: dict[int, QuantArgs] | None = None,
) -> tuple[int, float] | None:
    constants: dict[int, float] = {}
    for index, arg in enumerate(node.args[:2]):
        params = input_qparams.get(index) if input_qparams is not None else None
        value = _get_uniform_operand(arg, written, exported_program, params)
        if value is not None:
            constants[index] = value
    if len(constants) != 1:
        return None
    index, value = next(iter(constants.items()))
    variable = node.args[1 - index]
    if not isinstance(variable, torch.fx.Node):
        return None
    input_tensor = variable.meta.get("val")
    input_dtype = torch.float32 if input_qparams is None else torch.int8
    if not isinstance(input_tensor, torch.Tensor) or input_tensor.dtype != input_dtype:
        return None
    input_shape = input_tensor.shape
    output_shape = node.meta["val"].shape
    if len(input_shape) == len(output_shape) and all(
        statically_known_true(a == b) for a, b in zip(input_shape, output_shape)
    ):
        return index, value
    return None


def _get_uniform_operand(
    arg: object,
    written: set[torch.fx.Node],
    ep: ExportedProgram | None,
    qparams: QuantArgs | None,
) -> float | None:
    if isinstance(arg, (int, float)):
        return float(arg) if math.isfinite(arg) and qparams is None else None
    if not isinstance(arg, torch.fx.Node) or arg in written:
        return None
    target = _get_aten_target(arg)
    dtype = qparams.dtype if qparams is not None else torch.float32
    value: object = None
    if target in (torch.ops.aten.full.default, torch.ops.aten.full_like.default):
        if get_compute_dtype(arg) == dtype:
            value = get_arg(arg, "fill_value")
            if arg.meta.get("output_qparams", {}).get(0) == qparams:
                qparams = None
    else:
        with unset_fake_temporarily():
            tensor = get_constant_tensor(arg, ep)
            if tensor is None or tensor.dtype != dtype:
                return None
            lower, upper = torch.aminmax(tensor.detach())
            if lower.item() != upper.item():
                return None
            value = lower.item()
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if qparams is not None:
        with unset_fake_temporarily():
            code = torch.scalar_tensor(value, dtype=qparams.dtype)
            value = qparams.dequantize_value(code).item()
        if not math.isfinite(value):
            return None
    return float(value)


def _get_annotated_floor_div_constant(
    node: torch.fx.Node, written: set[torch.fx.Node]
) -> tuple[int, float] | None:
    if get_compute_dtype(node) != torch.float32:
        return None
    annotation = node.meta.get(Q_ANNOTATION_KEY)
    if (
        annotation is None
        or not annotation.input_qspec_map
        or not all(
            getattr(spec, "dtype", None) == torch.int8
            and spec.qscheme in (torch.per_tensor_affine, torch.per_tensor_symmetric)
            and not spec.is_dynamic
            for spec in (*annotation.input_qspec_map.values(), annotation.output_qspec)
        )
    ):
        return None
    return _get_floor_div_constant(node, written)
