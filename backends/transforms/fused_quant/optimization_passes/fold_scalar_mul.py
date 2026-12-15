# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_from_node,
    get_scale,
    get_zero_point,
)
from executorch.backends.transforms.permute_pass_utils import get_arg, set_arg
from executorch.backends.transforms.utils import compute_meta_val, get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from torch import fx
from torch.export import ExportedProgram


_DEQUANT_PER_TENSOR = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default

# Data-movement ops a per-tensor dequantize scale passes through unchanged.
_PASSTHROUGH_TARGETS = {
    exir_ops.edge.aten.permute_copy.default,
    exir_ops.edge.aten.view_copy.default,
}


def _is_foldable(scalar: float) -> bool:
    return scalar > 0.0 and math.isfinite(scalar)


def _fold_into_dequant(ep: ExportedProgram, node: fx.Node, scalar: float) -> bool:
    """Fold scalar into a dequant when only inp qparams are present.

    ``c * DQ_inp(x)`` (float output) becomes ``DQ_{inp*c}(x)``.
    """
    inp_qparams = get_qparams_from_node(node, "inp")
    assert inp_qparams is not None
    if not inp_qparams.is_per_tensor():
        return False

    dequant_scale = get_scale(ep, inp_qparams) * scalar
    if not _is_foldable(dequant_scale):
        return False

    inp = get_arg(node, "inp", fx.Node)
    with node.graph.inserting_before(node):
        dequant = node.graph.call_function(
            _DEQUANT_PER_TENSOR,
            args=(
                inp,
                dequant_scale,
                get_zero_point(ep, inp_qparams),
                inp_qparams.quant_min,
                inp_qparams.quant_max,
                inp.meta["val"].dtype,
            ),
            kwargs={"out_dtype": inp_qparams.dtype},
        )
        dequant.meta = node.meta.copy()
        dequant.meta["val"] = compute_meta_val(dequant)

    node.replace_all_uses_with(dequant)
    node.graph.erase_node(node)
    return True


def _aten_mul_operands(
    ep: ExportedProgram, node: fx.Node
) -> tuple[fx.Node, float] | None:
    """The tensor operand and the scalar of an edge ``aten.mul``: ``mul.Scalar``,
    or ``mul.Tensor`` with a single-element floating-point constant operand."""
    lhs, rhs = node.args[0], node.args[1]
    if node.target == exir_ops.edge.aten.mul.Scalar:
        if isinstance(lhs, fx.Node) and isinstance(rhs, (int, float)):
            return lhs, float(rhs)
        return None
    for tensor, other in ((lhs, rhs), (rhs, lhs)):
        if not isinstance(tensor, fx.Node) or not isinstance(other, fx.Node):
            continue
        constant = get_constant(ep, other)
        if (
            constant is not None
            and constant.numel() == 1
            and constant.is_floating_point()
        ):
            return tensor, float(constant.item())
    return None


def _dequant_through_passthrough(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node | None] | None:
    """Walk single-user permute/view ops up from ``node`` to a per-tensor
    dequantize; return it and the passthrough that reads it (None when ``node``
    is the dequantize)."""
    reader = None
    cursor = node
    while cursor.target in _PASSTHROUGH_TARGETS:
        if len(cursor.users) != 1:
            return None
        source = cursor.args[0]
        if not isinstance(source, fx.Node):
            return None
        reader, cursor = cursor, source
    if cursor.target != _DEQUANT_PER_TENSOR:
        return None
    return cursor, reader


def _fold_aten_mul_into_dequant(
    ep: ExportedProgram, node: fx.Node, fold_with_fork: bool
) -> bool:
    """``mul(DQ_s(x) [-> view/permute]*, c)`` becomes ``DQ_{s*c}(x) [-> view/permute]*``.

    A dequantize with other users is left alone unless ``fold_with_fork``, which
    gives the multiply's branch its own scaled dequantize.
    """
    operands = _aten_mul_operands(ep, node)
    if operands is None:
        return False
    tensor, scalar = operands
    if not _is_foldable(scalar):
        return False
    found = _dequant_through_passthrough(tensor)
    if found is None:
        return False
    dequant, reader = found
    if (
        node.meta["val"].shape != tensor.meta["val"].shape
        or node.meta["val"].dtype != tensor.meta["val"].dtype
    ):
        return False
    scale = get_arg(dequant, "scale")
    if not isinstance(scale, float):
        return False
    new_scale = scale * scalar
    if not _is_foldable(new_scale):
        return False

    if len(dequant.users) == 1:
        set_arg(dequant, "scale", new_scale)
    elif fold_with_fork:
        with node.graph.inserting_after(dequant):
            branch = node.graph.call_function(
                _DEQUANT_PER_TENSOR, args=dequant.args, kwargs=dequant.kwargs
            )
        branch.meta = dequant.meta.copy()
        set_arg(branch, "scale", new_scale)
        if reader is None:
            node.replace_input_with(dequant, branch)
            tensor = branch
        else:
            reader.replace_input_with(dequant, branch)
    else:
        return False

    node.replace_all_uses_with(tensor)
    node.graph.erase_node(node)
    return True


def _fold_into_dequant_quant(ep: ExportedProgram, node: fx.Node, scalar: float) -> bool:
    """Fold scalar into dequant scale when both inp and out qparams are present.

    ``Q_out(c * DQ_inp(x))`` becomes ``DQ_{inp*c}(x) -> Q_out``.
    """
    inp_qparams = get_qparams_from_node(node, "inp")
    out_qparams = get_qparams_from_node(node, "out")
    assert inp_qparams is not None and out_qparams is not None

    if not inp_qparams.is_per_tensor() or not out_qparams.is_per_tensor():
        return False

    dequant_scale = get_scale(ep, inp_qparams) * scalar
    if dequant_scale <= 0.0 or not math.isfinite(dequant_scale):
        return False

    inp = get_arg(node, "inp", fx.Node)
    with node.graph.inserting_before(node):
        dequant = node.graph.call_function(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(
                inp,
                dequant_scale,
                get_zero_point(ep, inp_qparams),
                inp_qparams.quant_min,
                inp_qparams.quant_max,
                inp.meta["val"].dtype,
            ),
            kwargs={"out_dtype": inp_qparams.dtype},
        )
        dequant.meta = node.meta.copy()
        dequant.meta["val"] = compute_meta_val(dequant)

        quant = node.graph.call_function(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(
                dequant,
                get_scale(ep, out_qparams),
                get_zero_point(ep, out_qparams),
                out_qparams.quant_min,
                out_qparams.quant_max,
                out_qparams.dtype,
            ),
        )
        quant.meta = node.meta.copy()
        quant.meta["val"] = compute_meta_val(quant)

    node.replace_all_uses_with(quant)
    node.graph.erase_node(node)
    return True


def _fold_into_quant(ep: ExportedProgram, node: fx.Node, scalar: float) -> bool:
    """Fold scalar into quant scale when only out qparams are present.

    ``Q_out(float_x * c)`` becomes ``Q_{out/c}(float_x)`` by dividing the
    quantize scale by the scalar: ``round(x * c / s) = round(x / (s / c))``.
    """
    out_qparams = get_qparams_from_node(node, "out")
    assert out_qparams is not None

    if not out_qparams.is_per_tensor():
        return False

    new_scale = get_scale(ep, out_qparams) / scalar
    if new_scale <= 0.0 or not math.isfinite(new_scale):
        return False

    inp = get_arg(node, "inp", fx.Node)
    with node.graph.inserting_before(node):
        quant = node.graph.call_function(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(
                inp,
                new_scale,
                get_zero_point(ep, out_qparams),
                out_qparams.quant_min,
                out_qparams.quant_max,
                out_qparams.dtype,
            ),
        )
        quant.meta = node.meta.copy()
        quant.meta["val"] = compute_meta_val(quant)

    node.replace_all_uses_with(quant)
    node.graph.erase_node(node)
    return True


def _fold_scalar_mul(ep: ExportedProgram, node: fx.Node) -> bool:
    other = get_arg(node, "other")
    if not isinstance(other, (int, float)):
        return False
    scalar = float(other)
    if not _is_foldable(scalar):
        return False

    inp_qparams = get_qparams_from_node(node, "inp")
    out_qparams = get_qparams_from_node(node, "out")

    if inp_qparams is not None and out_qparams is not None:
        return _fold_into_dequant_quant(ep, node, scalar)

    if inp_qparams is None and out_qparams is not None:
        return _fold_into_quant(ep, node, scalar)

    if inp_qparams is not None and out_qparams is None:
        return _fold_into_dequant(ep, node, scalar)

    return False


class FoldScalarMul(ExportedProgramPassBase):
    """Fold a positive scalar multiply into neighboring quantization ops.

    Handles three cases of ``fused_quant.mul.Scalar(x, c)``:

    1. Both input and output qparams present (fully quantized):
       ``Q_B(c * DQ_A(x))`` -> ``DQ_{A*c}(x) -> Q_B``, folding ``c`` into the
       dequant scale so later quant absorption can consume it.

    2. Only output qparams present (float input, quantized output):
       ``Q_B(float_x * c)`` -> ``Q_{B/c}(float_x)``, folding ``c`` into the
       quant scale by dividing it, eliminating the multiply entirely.

    3. Only input qparams present (quantized input, float output):
       ``c * DQ_A(x)`` -> ``DQ_{A*c}(x)``.

    It also folds a plain edge ``aten.mul`` (``mul.Scalar``, or ``mul.Tensor``
    with a single-element constant) whose input is a per-tensor dequantize,
    possibly behind single-user view/permute ops: ``c * DQ_A(x)`` ->
    ``DQ_{A*c}(x)``. A following quantize then becomes a scale ratio that
    ``QuantAbsorptionPass`` folds into the producer on the next iteration. A
    dequantize with other users is left alone unless ``fold_with_fork`` (the
    pipeline passes ``absorb_quant_with_fork``), in which case the multiply's
    branch gets its own scaled dequantize.

    Negative, zero, and non-finite scalars are left unchanged (they cannot be
    represented by a positive quantization scale). Per-channel qparams are
    also left unchanged.
    """

    def __init__(self, fold_with_fork: bool = False) -> None:
        super().__init__()
        self._fold_with_fork = fold_with_fork

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph = exported_program.graph_module.graph
        modified = False
        for node in graph.find_nodes(
            op="call_function", target=exir_ops.edge.fused_quant.mul.Scalar
        ):
            modified |= _fold_scalar_mul(exported_program, node)
        for target in (exir_ops.edge.aten.mul.Scalar, exir_ops.edge.aten.mul.Tensor):
            for node in graph.find_nodes(op="call_function", target=target):
                modified |= _fold_aten_mul_into_dequant(
                    exported_program, node, self._fold_with_fork
                )

        if modified:
            exported_program = constant_prop_pass(exported_program)
        return ExportedProgramPassResult(exported_program, modified)
