# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from collections.abc import Callable
from typing import Optional

import torch
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.dialects.fused_quant.ops import QuantParamsStruct
from executorch.frontends.fused_quant.colorer import claim, get_claim
from torch import fx
from torch._ops import OpOverload
from torch.export import ExportedProgram
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.utils._pytree import tree_map


_OpOverload = EdgeOpOverload | OpOverload
_QPARAM_FIELDS = ("scale", "zero_point", "dtype", "quant_min", "quant_max")
_SOURCE_META: tuple[str, ...] = (
    "stack_trace",
    "nn_module_stack",
    "source_fn_stack",
    "from_node",
    "original_aten",
    "torch_fn",
)


def insert_op_with_source_meta(
    source: fx.Node,
    target: Callable[..., object],
    args: tuple[fx.node.Argument, ...],
    *,
    inherit_source_identity: bool,
) -> fx.Node:
    """Insert an op with source provenance and compute result metadata from its fake inputs.

    Set ``inherit_source_identity`` to copy the source's debug handle, delegation
    tag, and backend claim to its replacement.
    """
    node = source.graph.call_function(target, args)
    keys = _SOURCE_META
    if inherit_source_identity:
        keys += ("debug_handle", "delegation_tag", "custom")
    node.meta.update({key: source.meta[key] for key in keys if key in source.meta})
    if inherit_source_identity and (backend := get_claim(source)) is not None:
        claim(node, backend)
    value = target(*fx.map_arg(args, lambda arg: arg.meta["val"]))
    node.meta["val"] = value
    if source.meta.get("tensor_meta") is not None:
        node.meta["tensor_meta"] = tree_map(_extract_tensor_metadata, value)
    if "type" in source.meta:
        node.meta["type"] = type(value)
    return node


def insert_permute_copy(
    source_op: fx.Node, tensor: fx.Node, dims: list[int]
) -> fx.Node:
    """Insert a permute_copy node with source provenance and fresh result metadata."""
    return insert_op_with_source_meta(
        source_op,
        exir_ops.edge.aten.permute_copy.default,
        (tensor, dims),
        inherit_source_identity=False,
    )


def split_fused_arg_names(target: _OpOverload) -> tuple[list[str], list[str]]:
    """Split a fused op's schema into quantized inputs and extra arguments."""
    names = [argument.name for argument in target._schema.arguments]
    try:
        first_qparam = next(
            index for index, name in enumerate(names) if name.endswith("_scale")
        )
    except StopIteration as error:
        raise ValueError(f"Fused op {target} has no qparam blocks") from error

    input_names = names[:first_qparam]
    cursor = first_qparam
    for prefix in (*input_names, "out"):
        expected = [f"{prefix}_{field}" for field in _QPARAM_FIELDS]
        actual = names[cursor : cursor + len(_QPARAM_FIELDS)]
        if actual != expected:
            raise ValueError(
                f"Fused op {target} does not follow the qparam argument convention: "
                f"expected {expected}, got {actual}"
            )
        cursor += len(_QPARAM_FIELDS)
    return input_names, names[cursor:]


def is_quantize_node(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.quantized_decomposed.quantize_per_tensor.default,
        torch.ops.quantized_decomposed.quantize_per_channel.default,
        torch.ops.torchao.quantize_affine.default,
    )


def is_dequantize_node(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        torch.ops.quantized_decomposed.dequantize_per_channel.default,
        torch.ops.torchao.dequantize_affine.default,
    )


def is_affine_quant_node(node: fx.Node) -> bool:
    """Check if a node is a torchao affine quantize/dequantize op.

    Affine nodes carry an explicit ``block_size`` and a full-rank scale/zero_point
    whose shape already encodes the block layout -- exactly QuantParamsStruct's
    convention, covering per-tensor/channel/group/blockwise uniformly with no axis.
    """
    return node.target in (
        torch.ops.torchao.quantize_affine.default,
        torch.ops.torchao.dequantize_affine.default,
    )


def is_per_tensor_quant_node(node: fx.Node) -> bool:
    """Check if a quantize/dequantize node is per-tensor."""
    return node.target in (
        torch.ops.quantized_decomposed.quantize_per_tensor.default,
        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
    )


def is_per_channel_quant_node(node: fx.Node) -> bool:
    """Check if a quantize/dequantize node is per-channel."""
    return node.target in (
        torch.ops.quantized_decomposed.quantize_per_channel.default,
        torch.ops.quantized_decomposed.dequantize_per_channel.default,
    )


def get_qparams_from_node(
    node: fx.Node, prefix: str
) -> Optional[QuantParamsStruct[fx.Node]]:
    """Extract QuantParamsStruct from a node's flat args by prefix.

    Returns None if both scale and zero_point are None (unquantized).
    Raises ValueError if only one of scale/zero_point is None.
    """
    scale = get_arg(node, f"{prefix}_scale", Optional[fx.Node])
    zero_point = get_arg(node, f"{prefix}_zero_point", Optional[fx.Node])
    if scale is None and zero_point is None:
        return None
    if (scale is None) != (zero_point is None):
        raise ValueError(
            f"{prefix}_scale and {prefix}_zero_point must both be None or both be "
            f"provided on node {node.name}"
        )
    assert scale is not None and zero_point is not None
    return QuantParamsStruct(
        scale=scale,
        zero_point=zero_point,
        dtype=get_arg(node, f"{prefix}_dtype", torch.dtype),
        quant_min=get_arg(node, f"{prefix}_quant_min", int),
        quant_max=get_arg(node, f"{prefix}_quant_max", int),
    )


def has_only_per_tensor_qparams(node: fx.Node) -> bool:
    """Whether every qparam block of the fused op ``node`` is per-tensor."""
    assert isinstance(node.target, (EdgeOpOverload, OpOverload))
    input_names, _ = split_fused_arg_names(node.target)
    for prefix in (*input_names, "out"):
        qparams = get_qparams_from_node(node, prefix)
        if qparams is not None and not qparams.is_per_tensor():
            return False
    return True


def get_qparams_flat(node: fx.Node, prefix: str) -> list[torch.fx.node.Argument]:
    """Get the 5 flat qparams values from a node for pass-through to another op."""
    return [
        get_arg(node, f"{prefix}_scale"),
        get_arg(node, f"{prefix}_zero_point"),
        get_arg(node, f"{prefix}_dtype"),
        get_arg(node, f"{prefix}_quant_min"),
        get_arg(node, f"{prefix}_quant_max"),
    ]


def get_scale(ep: ExportedProgram, qp: "QuantParamsStruct[fx.Node]") -> float:
    """Read a per-tensor scale value from its qparams.

    Per-tensor qparams are 0-dim lifted constants (placeholders) post-export;
    resolve the backing tensor and return its Python scalar.
    """
    value = get_constant(ep, qp.scale)
    assert (
        value is not None
    ), f"expected a lifted-constant qparam for {qp.scale.name}, got op={qp.scale.op}"
    return float(value.item())


def get_zero_point(ep: ExportedProgram, qp: "QuantParamsStruct[fx.Node]") -> int:
    """Read a per-tensor zero_point value from its qparams. See get_scale."""
    value = get_constant(ep, qp.zero_point)
    assert value is not None, (
        f"expected a lifted-constant qparam for {qp.zero_point.name}, "
        f"got op={qp.zero_point.op}"
    )
    return int(value.item())
