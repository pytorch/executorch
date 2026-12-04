# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import operator
from typing import Any, cast, Optional

import executorch.exir.dialects.fused_quant.ops  # noqa
import torch
from executorch.backends.transforms.fused_quant.graph_utils import (
    is_affine_quant_node,
    is_dequantize_node,
    is_per_channel_quant_node,
    is_per_tensor_quant_node,
    is_quantize_node,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import add_constant, is_param_node
from torch import fx
from torch._ops import OpOverload
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind

_NULL_QPARAMS: list[torch.fx.node.Argument] = [None, None, torch.uint8, 0, 0]

QParamsFlat = tuple[fx.Node, fx.Node, torch.dtype, int, int]


def _create_qparams_from_node(
    node: fx.Node, exported_program: ExportedProgram, out_dtype: torch.dtype
) -> QParamsFlat:
    """Extract QuantParams from a quantize or dequantize node.

    For per-tensor quantization, creates scalar tensors for scale and zero_point.
    For per-channel quantization, uses the existing tensor nodes and extracts axis.

    Args:
        node: A quantize or dequantize node (per-tensor or per-channel).
        exported_program: The program to add new nodes and constants to.
        out_dtype: The dtype after applying quantization/dequantization

    Returns:
        A QuantParamsNode tuple.
    """
    graph = exported_program.graph
    quant_min = get_arg(node, "quant_min")
    quant_max = get_arg(node, "quant_max")

    if is_affine_quant_node(node):
        # verify_canonical_affine_qdq guarantees a full-rank scale/zero_point
        # whose shape encodes the block layout -- exactly QuantParamsStruct's
        # convention -- and explicit bounds, so they pass straight through.
        scale_node = get_arg(node, "scale", fx.Node)
        zp_node = get_arg(node, "zero_point", fx.Node)
        # pyrefly: ignore [bad-return]
        return (scale_node, zp_node, out_dtype, quant_min, quant_max)

    if is_per_tensor_quant_node(node):
        # Per-tensor scale/zero_point arrive as inline scalars; lift them to
        # constants so they match the per-channel qparam representation.
        scale = torch.tensor(get_arg(node, "scale", float), dtype=torch.float32)
        zero_point = torch.tensor(get_arg(node, "zero_point", int), dtype=torch.int64)
        scale_node = add_constant(
            exported_program, "_scale", scale, node, InputKind.CONSTANT_TENSOR
        )
        zp_node = add_constant(
            exported_program, "_zero_point", zero_point, node, InputKind.CONSTANT_TENSOR
        )
        # pyrefly: ignore [bad-return]
        return (scale_node, zp_node, out_dtype, quant_min, quant_max)
    elif is_per_channel_quant_node(node):
        # Per-channel: QuantParamsStruct encodes granularity by the scale's shape
        # (no axis), so reshape the 1D [C] scale/zero_point to full rank --
        # [1, .., C, .., 1] with C at `axis` -- giving block_size 1 along the
        # channel axis and full along the rest.
        scale_node = get_arg(node, "scales", fx.Node)
        zp_node = get_arg(node, "zero_points", fx.Node)
        axis = get_arg(node, "axis", int)
        input_node = get_arg(node, "input", fx.Node)
        view_shape = [1] * input_node.meta["val"].ndim
        view_shape[axis] = -1
        with graph.inserting_before(node):
            scale_view = graph.call_function(
                torch.ops.aten.view.default, args=(scale_node, view_shape)
            )
            zp_view = graph.call_function(
                torch.ops.aten.view.default, args=(zp_node, view_shape)
            )
        scale_view.meta["val"] = scale_node.meta["val"].reshape(view_shape)
        zp_view.meta["val"] = zp_node.meta["val"].reshape(view_shape)
        # pyrefly: ignore [bad-return]
        return (scale_view, zp_view, out_dtype, quant_min, quant_max)

    raise ValueError(f"Unsupported quantize node: {node}")


def create_qparams_from_dequant_node(
    dequant_node: fx.Node,
    exported_program: ExportedProgram,
) -> QParamsFlat:
    """Extract QuantParams from a dequantize node."""
    assert is_dequantize_node(dequant_node)
    out_dtype = (
        dequant_node.meta["val"].dtype
        if is_affine_quant_node(dequant_node)
        else get_arg(dequant_node, "out_dtype", Optional[torch.dtype]) or torch.float32
    )
    return _create_qparams_from_node(dequant_node, exported_program, out_dtype)


def create_qparams_from_quant_node(
    quant_node: fx.Node,
    exported_program: ExportedProgram,
) -> QParamsFlat:
    """Extract QuantParams from a quantize node."""
    assert is_quantize_node(quant_node)
    # Affine quant names the quantized dtype `output_dtype`; quantized_decomposed
    # per-tensor/channel ops name it `dtype`.
    dtype_arg = "output_dtype" if is_affine_quant_node(quant_node) else "dtype"
    out_dtype = get_arg(quant_node, dtype_arg, torch.dtype)
    return _create_qparams_from_node(quant_node, exported_program, out_dtype)


def arg_names(target: OpOverload) -> list[str]:
    """The op's schema argument names, in schema order.

    The first arg is exposed as self on some schemas but as input to get_arg
    (torch.fx normalizes self -> input since self can't be a keyword-argument
    name); this normalizes to the get_arg spelling so edge names resolve directly.
    """
    return ["input" if a.name == "self" else a.name for a in target._schema.arguments]


def output_node(node: fx.Node, output_index: int = 0) -> Optional[fx.Node]:
    """The node carrying output output_index of node.

    A single-output op *is* its output; a multi-output op (native_layer_norm,
    max_pool2d_with_indices) unpacks each output via getitem(node, output_index).
    Returns None when that output node is absent.
    """
    if not isinstance(node.meta.get("val"), (tuple, list)):
        return node
    for user in node.users:
        if user.target is operator.getitem and user.args[1] == output_index:
            return user
    return None


def _get_extra_args(
    node: fx.Node,
    tensor_input_names: set[str],
    fused_target: OpOverload,
) -> list[torch.fx.node.Argument]:
    """Args of node that are neither tensor inputs nor qparam-bearing.

    Everything whose (normalized) schema name is not a tensor input
    (stride/padding/groups, alpha, a scalar operand, normalized_shape/weight/bias,
    dim/mask_type, ...) is threaded into the fused op by matching schema arg name.
    A name the fused op does not accept is an unsupported lowering and raises.
    """
    fused_arg_names = set(arg_names(fused_target))

    extra_args: list[torch.fx.node.Argument] = []
    for name in arg_names(cast(OpOverload, node.target)):
        if name in tensor_input_names:
            continue
        if name not in fused_arg_names:
            raise ValueError(
                f"Unsupported ATen arg: {name} from {node.target} "
                f"when fusing to {fused_target}"
            )
        extra_args.append(get_arg(node, name))
    return extra_args


def _build_fused_args(
    exported_program: ExportedProgram,
    node: fx.Node,
    dequant_inputs: dict[str, fx.Node],
    quant_outputs: dict[int, fx.Node],
    fused_target: OpOverload,
    ordered_input_names: list[str],
    output_indices: list[int],
) -> list[torch.fx.node.Argument]:
    """Build the flat fused-op arg list:
        (tensor_inputs..., per-input qparams..., per-output qparams..., extra_args...)

    Tensor inputs are emitted in schema order, one qparams block each (from the
    feeding dequant, or null when the edge is unquantized), then one output qparams
    block per entry in output_indices (ascending; from the consuming quantize,
    or null), then the remaining args by name.

    Newly created qparams (scale/zero_point) nodes may not be topologically
    ordered relative to the fused op; the caller relies on a later legalize_graph.
    """
    tensor_inputs: list[torch.fx.node.Argument] = []
    input_qparams: list[Optional[QParamsFlat]] = []
    for name in ordered_input_names:
        dequant = dequant_inputs.get(name)
        if dequant is not None:
            tensor_inputs.append(get_arg(dequant, "input"))
            input_qparams.append(
                create_qparams_from_dequant_node(dequant, exported_program)
            )
        else:
            tensor_inputs.append(get_arg(node, name))
            input_qparams.append(None)

    out_qparams_blocks: list[Optional[QParamsFlat]] = []
    for output_index in output_indices:
        quant_node = quant_outputs.get(output_index)
        out_qparams_blocks.append(
            create_qparams_from_quant_node(quant_node, exported_program)
            if quant_node is not None
            else None
        )

    extra_args = _get_extra_args(node, set(ordered_input_names), fused_target)

    fused_args_list: list[torch.fx.node.Argument] = []
    fused_args_list.extend(tensor_inputs)
    for qp in [*input_qparams, *out_qparams_blocks]:
        fused_args_list.extend(qp if qp is not None else _NULL_QPARAMS)
    fused_args_list.extend(extra_args)
    return fused_args_list


def _rewire_multi_output(
    graph: fx.Graph,
    node: fx.Node,
    fused_op: fx.Node,
    quant_outputs: dict[int, fx.Node],
) -> None:
    """Rewire a multi-output op to its tuple-returning fused replacement.

    The fused op returns a same-arity tuple, so the existing getitem accessors are
    repointed from node to fused_op. For each quantized output the getitem
    now already yields the quantized dtype, so its downstream quantize is redundant
    and is collapsed away.
    """
    node.replace_all_uses_with(fused_op)
    for quant_node in quant_outputs.values():
        getitem = quant_node.all_input_nodes[0]
        getitem.meta["val"] = quant_node.meta["val"]
        quant_node.replace_all_uses_with(getitem)
        graph.erase_node(quant_node)
    graph.erase_node(node)


def _rewire_single_output(
    graph: fx.Graph,
    node: fx.Node,
    fused_op: fx.Node,
    quant_outputs: dict[int, fx.Node],
) -> None:
    """Rewire a single-output op: replace its quantize user (or the op) with fused_op."""
    quant_out = quant_outputs.get(0)
    if quant_out is not None:
        quant_out.replace_all_uses_with(fused_op)
        graph.erase_node(quant_out)
    else:
        node.replace_all_uses_with(fused_op)
    graph.erase_node(node)


def _fused_meta(
    node: fx.Node,
    quant_outputs: dict[int, fx.Node],
) -> dict[str, Any]:
    meta = node.meta.copy()
    output_val = meta["val"]
    if isinstance(output_val, (tuple, list)):
        output_values = list(output_val)
        for output_index, quant_output in quant_outputs.items():
            output_values[output_index] = quant_output.meta["val"]
        meta["val"] = (
            tuple(output_values) if isinstance(output_val, tuple) else output_values
        )
    elif quant_outputs:
        assert len(quant_outputs) == 1
        quant_output = next(iter(quant_outputs.values()))
        meta["val"] = quant_output.meta["val"]
    return meta


def verify_canonical_affine_qdq(exported_program: ExportedProgram) -> None:
    """Raise unless every torchao affine quantize/dequantize is in the form fusion
    reads: explicit quant_min/quant_max, a zero point, and full-rank scale/zero
    point whose shape encodes the block layout
    (block_size[i] = input.shape[i] // scale.shape[i]).

    torchao also accepts omitted bounds, an absent zero point and flat qparams;
    such a model must be canonicalized before fusion.
    """
    bad = []
    for node in exported_program.graph.nodes:
        if not is_affine_quant_node(node):
            continue
        input_shape = get_arg(node, "input", fx.Node).meta["val"].shape
        block_size = get_arg(node, "block_size", list)
        layout = [dim // block for dim, block in zip(input_shape, block_size)]
        zero_point = get_arg(node, "zero_point")
        if (
            get_arg(node, "quant_min") is None
            or get_arg(node, "quant_max") is None
            or not isinstance(zero_point, fx.Node)
            or any(
                list(qparam.meta["val"].shape) != layout
                for qparam in (get_arg(node, "scale", fx.Node), zero_point)
            )
        ):
            bad.append(f"{node.name} (expected scale/zero_point shape {layout})")
    if bad:
        raise ValueError(
            "affine q/dq is not canonical; it needs explicit quant_min/quant_max "
            "and a zero_point and scale in the block layout: " + ", ".join(bad)
        )


def absorbable_dequantize(arg: fx.Node) -> Optional[fx.Node]:
    """arg, an op input, if fusion can fold it into the op as a dequantize."""
    if is_dequantize_node(arg) and len(arg.users) == 1:
        return arg
    return None


def absorbable_quantize(
    exported_program: ExportedProgram, accessor: fx.Node
) -> Optional[fx.Node]:
    """The quantize that fusion can fold into the op output read by accessor, if
    any: the accessor's only user, with constant qparams."""
    if len(accessor.users) != 1:
        return None
    quant = next(iter(accessor.users))
    if is_quantize_node(quant) and all(
        n is accessor or is_param_node(exported_program, n)
        for n in quant.all_input_nodes
    ):
        return quant
    return None


def fuse_aten(
    exported_program: ExportedProgram,
    node: fx.Node,
    fused_target: OpOverload,
    activation_names: tuple[str, ...],
    weight_names: tuple[str, ...] = (),
    other_names: tuple[str, ...] = (),
    output_indices: tuple[int, ...] = (0,),
) -> fx.Node:
    """Generic fusion for an ATen op whose fused replacement follows the
    fused_quant arg convention: (tensor_inputs..., per-input qparams...,
    per-output qparams..., extra_args...).

    Detects the dequant -> op -> quant pattern around node and replaces it with
    a single fused_target node, which is returned.
    """
    tensor_input_names = {*activation_names, *weight_names, *other_names}
    # Tensor inputs in schema order (so the fused op's positional prefix lines up);
    # this also drops any name the op's schema does not have.
    ordered_input_names = [
        n for n in arg_names(cast(OpOverload, node.target)) if n in tensor_input_names
    ]
    output_indices = tuple(sorted(set(output_indices)))

    # Detect the dequant -> op -> quant structure. Every tensor input is checked for a
    # feeding dequant.
    dequant_inputs: dict[str, fx.Node] = {}
    for name in ordered_input_names:
        arg = get_arg(node, name)
        if isinstance(arg, fx.Node) and absorbable_dequantize(arg):
            dequant_inputs[name] = arg

    quant_outputs: dict[int, fx.Node] = {}
    for output_index in output_indices:
        accessor = output_node(node, output_index)
        quant = (
            absorbable_quantize(exported_program, accessor)
            if accessor is not None
            else None
        )
        if quant is not None:
            quant_outputs[output_index] = quant

    if not dequant_inputs and not quant_outputs:
        raise ValueError(
            f"fuse_aten: {node.target} node {node.name!r} has no quantized input "
            "or output to fuse (expected a surrounding dequantize/quantize)."
        )

    graph = node.graph
    fused_meta = _fused_meta(node, quant_outputs)
    multi_output = isinstance(node.meta["val"], (tuple, list))

    fused_args_list = _build_fused_args(
        exported_program,
        node,
        dequant_inputs,
        quant_outputs,
        fused_target,
        ordered_input_names,
        list(output_indices),
    )

    # Insert the fused op before node. Newly created qparams nodes may land after
    # it (created in front of downstream quantize nodes), leaving the graph
    # topologically invalid here; the caller relegalizes once after all fusions.
    with graph.inserting_before(node):
        fused_op = graph.call_function(fused_target, args=tuple(fused_args_list))
    fused_op.meta = fused_meta

    if multi_output:
        _rewire_multi_output(graph, node, fused_op, quant_outputs)
    else:
        _rewire_single_output(graph, node, fused_op, quant_outputs)

    # set(): the same dequant can feed two inputs (e.g. x * x), so dedup before
    # erasing to avoid a redundant erase of an already-removed node.
    for dequant_node in set(dequant_inputs.values()):
        if not dequant_node.users:
            graph.erase_node(dequant_node)

    return fused_op
