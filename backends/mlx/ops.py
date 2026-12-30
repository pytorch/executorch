#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#

"""
MLX Op Handlers - registered handlers for converting ATen/custom ops to MLX.

This module contains all the op handler functions registered with the MLXOpRegistry.
Each handler converts a specific PyTorch operation to the corresponding MLX graph node.
"""

from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from executorch.backends.mlx.builder.op_helpers import (
    emit_add_int,
    emit_floordiv,
    emit_if_else,
    emit_leading_block,
    emit_lifted_constant,
    emit_product,
    emit_quantized_biases,
    emit_shape,
    emit_sub_int,
    get_aten_target_normalized,
    parse_dequant_node,
    regroup_affine_scales,
    to_mlx_qparams,
    torch_dtype_to_scalar_type,
)
from executorch.backends.mlx.builder.op_registry import REGISTRY
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.builder.slot_manager import IdSpace, IdType, Slot
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    AbsNode,
    AddIntNode,
    AddmmNode,
    AddNode,
    AllNode,
    AnyNode,
    ARangeNode,
    ArccoshNode,
    ArccosNode,
    ArcsinhNode,
    ArcsinNode,
    ArctanhNode,
    ArctanNode,
    ArgmaxNode,
    ArgminNode,
    ArgPartitionNode,
    ArgsortNode,
    AsStridedNode,
    AsTypeNode,
    Atan2Node,
    BitwiseAndNode,
    BitwiseInvertNode,
    BitwiseOrNode,
    BitwiseXorNode,
    BroadcastToNode,
    CeilNode,
    ClipNode,
    ConcatenateNode,
    ContiguousNode,
    Conv1DNode,
    Conv2DNode,
    Conv3DNode,
    ConvTranspose1DNode,
    ConvTranspose2DNode,
    ConvTranspose3DNode,
    CoshNode,
    CosNode,
    CummaxNode,
    CumsumNode,
    DequantizeNode,
    DivideNode,
    EqualNode,
    ErfNode,
    ExpandDimsNode,
    Expm1Node,
    ExpNode,
    FlipNode,
    FloatOrVid,
    FloorDivideIntNode,
    FloorDivideNode,
    FloorNode,
    FullLikeNode,
    FullNode,
    GatherNode,
    GeluNode,
    GreaterEqualNode,
    GreaterNode,
    IdCopyNode,
    IndexCopyNode,
    IntOrVid,
    IntOrVidOrTid,
    ItemIntNode,
    LayerNormNode,
    LessEqualNode,
    LessNode,
    Log10Node,
    Log1pNode,
    Log2Node,
    LogAddExpNode,
    LogicalAndNode,
    LogicalNotNode,
    LogicalOrNode,
    LogNode,
    LogSumExpNode,
    MaximumNode,
    MaxNode,
    MeanNode,
    MinimumNode,
    MinNode,
    ModIntNode,
    MultiplyIntNode,
    MultiplyNode,
    NegNode,
    NotEqualNode,
    PadNode,
    PartitionNode,
    PowerNode,
    ProdNode,
    PutAlongAxisNode,
    RandomBitsNode,
    ReciprocalNode,
    RemainderNode,
    RepeatNode,
    ReshapeNode,
    RMSNormNode,
    RollNode,
    RopeNode,
    RoundNode,
    RsqrtNode,
    ScatterAddNode,
    ScatterNode,
    SdpaNode,
    SigmoidNode,
    SignNode,
    SiluNode,
    SinhNode,
    SinNode,
    SliceNode,
    SliceUpdateNode,
    SoftmaxNode,
    SortNode,
    SplitNode,
    SqrtNode,
    SquareNode,
    SqueezeNode,
    StackNode,
    StdNode,
    SubtractIntNode,
    SubtractNode,
    SumNode,
    SymSizeNode,
    TakeAlongAxisNode,
    TakeNode,
    TanhNode,
    TanNode,
    TileNode,
    TransposeNode,
    TrilNode,
    TriuNode,
    TruncNode,
    UpdateAndAttendNode,
    VarNode,
    VidOrTid,
    WhereNode,
)

# The coding style is for handlers to register against aten targets
# The corresponding edge ops are automatically registered
# For ops that are not in aten (e.g., dim order ops), directly register on exir_ops
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.reinplace import _derive_edge_inplace_overload

# Registers kvcache::update_and_attend, the neutral off-graph KV-cache op this
# backend lowers below.
from executorch.extension.llm.cache import (  # noqa: F401
    update_and_attend as _kvcache_op,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.node import Node

_LEAKY_RELU_DEFAULT_NEGATIVE_SLOPE = 0.01


def require_static_int(value: Any, param_name: str, op_name: str) -> None:
    """
    Validate that a parameter is a static integer (not a Slot/SymInt).

    Raises NotImplementedError if the value is dynamic.

    Args:
        value: The parameter value to check
        param_name: Name of the parameter (for error message)
        op_name: Name of the operation (for error message)
    """
    if isinstance(value, Slot) or not isinstance(value, int):
        raise NotImplementedError(
            f"{op_name} with dynamic {param_name} is not supported. "
            f"{param_name} requires a static int32 value, but got {value} (type={type(value).__name__})."
        )


def require_static_float(value: Any, param_name: str, op_name: str) -> None:
    """
    Validate that a parameter is a static float (not a Slot/SymFloat).

    Raises NotImplementedError if the value is dynamic.

    Args:
        value: The parameter value to check
        param_name: Name of the parameter (for error message)
        op_name: Name of the operation (for error message)
    """
    if isinstance(value, Slot) or not isinstance(value, (int, float)):
        raise NotImplementedError(
            f"{op_name} with dynamic {param_name} is not supported. "
            f"{param_name} requires a static float value, but got {value} (type={type(value).__name__})."
        )


def require_static_ints(
    values: Union[List[Any], Any], param_name: str, op_name: str
) -> None:
    """
    Validate that all values in a list are static integers (not Slots/SymInts).

    Raises NotImplementedError if any value is dynamic.

    Args:
        values: List of values to check, or a single value
        param_name: Name of the parameter (for error message)
        op_name: Name of the operation (for error message)
    """
    if not isinstance(values, list):
        values = [values]

    for v in values:
        require_static_int(v, param_name, op_name)


def require_args(
    args: List[Any],
    min_count: int,
    max_count: int,
    op_name: str,
) -> None:
    """
    Validate that args count is within expected range.

    Raises ValueError if the count is outside the expected range.

    Args:
        args: The handler args list
        min_count: Minimum number of args expected
        max_count: Maximum number of args expected
        op_name: Name of the operation (for error message)
    """
    if not (min_count <= len(args) <= max_count):
        if min_count == max_count:
            raise ValueError(f"{op_name}: expected {min_count} args, got {len(args)}")
        raise ValueError(
            f"{op_name}: expected {min_count}-{max_count} args, got {len(args)}"
        )


def require_kwargs(
    kwargs: Dict[str, Any],
    allowed: Set[str],
    op_name: str,
) -> None:
    """
    Validate that only allowed kwargs are present.

    Raises ValueError if unexpected kwargs are found.

    Args:
        kwargs: The handler kwargs dict
        allowed: Set of allowed kwarg names
        op_name: Name of the operation (for error message)
    """
    unexpected = set(kwargs.keys()) - allowed
    if unexpected:
        raise ValueError(f"{op_name}: unexpected kwargs: {unexpected}")


def require_contiguous_format(
    *,
    layout=None,
    memory_format=None,
    dim_order=None,
    op_name: str,
) -> None:
    """
    Validate that layout/memory_format/dim_order specify contiguous format.

    MLX only supports contiguous (strided) tensors. Raises ValueError if
    sparse layouts or non-contiguous memory formats are requested.

    Args:
        layout: The torch layout (e.g., torch.strided, torch.sparse_coo)
        memory_format: The torch memory format (e.g., torch.contiguous_format,
            torch.channels_last)
        dim_order: The dimension order (list of ints, identity = contiguous)
        op_name: Name of the operation (for error message)
    """
    if layout is not None and layout != torch.strided:
        raise ValueError(f"{op_name}: only strided layout supported, got {layout}")

    if memory_format is not None and memory_format not in (
        torch.contiguous_format,
        torch.preserve_format,
    ):
        raise ValueError(
            f"{op_name}: only contiguous memory format supported, got {memory_format}"
        )

    if dim_order is not None:
        if list(dim_order) != list(range(len(dim_order))):
            raise ValueError(
                f"{op_name}: only contiguous dim_order supported, got {dim_order}"
            )


def is_static_value(value: Any) -> bool:
    """
    Check if a value is static (not a Slot/SymInt).

    Returns:
        True if the value is a static scalar (int, float, bool), False otherwise
    """
    return not isinstance(value, Slot)


def used_getitem_indices(n: Node) -> Set[int]:
    """Return the set of getitem indices actually consumed downstream.

    Only includes indices where the getitem node has at least one user.
    """
    return {
        user.args[1]
        for user in n.users
        if user.target == operator.getitem and len(user.users) > 0
    }


def normalize_reduction_dim(
    args: List[Any], start_idx: int = 1
) -> Tuple[Optional[List[int]], bool]:
    """
    Normalize dim argument for reduction operations.

    Extracts and normalizes the dim argument from handler args, returning a list of axes
    and the keepdim flag. Handles both list-based dims (e.g., sum.dim_IntList) and
    single int dims (e.g., prod.dim_int).

    Args:
        args: The handler args list
        start_idx: Index where the dim argument starts (default 1, after self)

    Returns:
        Tuple of (axes, keepdim) where:
        - axes: List of dimension indices, or empty list for reduce-all
        - keepdim: Boolean keepdim flag (default False)
    """
    if len(args) > start_idx and isinstance(args[start_idx], (list, tuple)):
        dim = list(args[start_idx])
        keepdim = args[start_idx + 1] if len(args) > start_idx + 1 else False
    elif len(args) > start_idx and isinstance(args[start_idx], int):
        dim = [args[start_idx]]
        keepdim = args[start_idx + 1] if len(args) > start_idx + 1 else False
    else:
        dim = []
        keepdim = False

    return dim, keepdim


_UNARY_OPS: List[Tuple[Any, Any, str]] = [
    # Activations
    (torch.ops.aten.silu.default, SiluNode, "aten.silu"),
    (torch.ops.aten.sigmoid.default, SigmoidNode, "aten.sigmoid"),
    (torch.ops.aten.tanh.default, TanhNode, "aten.tanh"),
    # Reciprocal square root
    (torch.ops.aten.rsqrt.default, RsqrtNode, "aten.rsqrt"),
    # Rounding
    (torch.ops.aten.floor.default, FloorNode, "aten.floor"),
    (torch.ops.aten.ceil.default, CeilNode, "aten.ceil"),
    (torch.ops.aten.trunc.default, TruncNode, "aten.trunc"),
    # Powers / roots
    (torch.ops.aten.square.default, SquareNode, "aten.square"),
    (torch.ops.aten.exp.default, ExpNode, "aten.exp"),
    (torch.ops.aten.sqrt.default, SqrtNode, "aten.sqrt"),
    (torch.ops.aten.reciprocal.default, ReciprocalNode, "aten.reciprocal"),
    # Trigonometric
    (torch.ops.aten.sin.default, SinNode, "aten.sin"),
    (torch.ops.aten.cos.default, CosNode, "aten.cos"),
    (torch.ops.aten.tan.default, TanNode, "aten.tan"),
    (torch.ops.aten.asin.default, ArcsinNode, "aten.asin"),
    (torch.ops.aten.acos.default, ArccosNode, "aten.acos"),
    (torch.ops.aten.atan.default, ArctanNode, "aten.atan"),
    # Hyperbolic
    (torch.ops.aten.sinh.default, SinhNode, "aten.sinh"),
    (torch.ops.aten.cosh.default, CoshNode, "aten.cosh"),
    (torch.ops.aten.asinh.default, ArcsinhNode, "aten.asinh"),
    (torch.ops.aten.acosh.default, ArccoshNode, "aten.acosh"),
    (torch.ops.aten.atanh.default, ArctanhNode, "aten.atanh"),
    # Logarithmic
    (torch.ops.aten.log.default, LogNode, "aten.log"),
    (torch.ops.aten.log2.default, Log2Node, "aten.log2"),
    (torch.ops.aten.log10.default, Log10Node, "aten.log10"),
    (torch.ops.aten.log1p.default, Log1pNode, "aten.log1p"),
    # Special
    (torch.ops.aten.erf.default, ErfNode, "aten.erf"),
    (torch.ops.aten.expm1.default, Expm1Node, "aten.expm1"),
    # Sign / magnitude
    (torch.ops.aten.abs.default, AbsNode, "aten.abs"),
    (torch.ops.aten.neg.default, NegNode, "aten.neg"),
    (torch.ops.aten.sign.default, SignNode, "aten.sign"),
    # Logical
    (torch.ops.aten.logical_not.default, LogicalNotNode, "aten.logical_not"),
]


def _make_unary_handler(node_cls: Any, op_name: str):
    """Create a handler for a simple unary op: x → node_cls(x, out)."""

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 1, 1, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        x = args[0]
        out = P.make_or_get_slot(n)
        P.emit(node_cls(x=P.slot_to_tid(x), out=P.slot_to_tid(out)))
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven unary op)."
    return handler


for _target, _node_cls, _op_name in _UNARY_OPS:
    REGISTRY.register(target=[_target])(_make_unary_handler(_node_cls, _op_name))


def _make_inplace_unary_handler(node_cls: Any, op_name: str):
    """Create a handler for an in-place unary op (e.g. aten.exp_).

    These nodes are produced by the MLX reinplace pass (see passes.py), which
    only rewrites a functional op to its in-place form when the input is a dead,
    single-use temp. We bind the node's output slot to that input slot and emit
    with out_tid == in_tid so MLX donates the input buffer at eval time (same
    mechanism as SLICE_UPDATE/INDEX_COPY). If the input is not a reusable temp
    (defensive — should not happen given the reinplace safety analysis), fall
    back to allocating a fresh output slot.
    """

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 1, 1, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        x = args[0]
        input_node = n.args[0]
        # Only alias when n produces a fresh temp (no pre-assigned slot). Graph
        # outputs / mutable buffers already own an Output/MutableBuffer slot
        # (from _make_io_slots) and must keep it, so fall back to functional for
        # those — donation on a terminal output is worthless anyway (it's copied
        # out). Also require the input to be a dead, single-use temp.
        if (
            P.slot_manager.get_slot(n) is None
            and isinstance(x, Slot)
            and x.id_space == IdSpace.Temp
            and isinstance(input_node, Node)
            and len(input_node.users) == 1
        ):
            # Reuse the dead input temp's slot as the output (out == in). The
            # builder's slot-lifetime transfer (program_builder._mark_read) keeps
            # this slot alive until n's own users are done.
            P.set_slot(n, x)
            P.emit(node_cls(x=P.slot_to_tid(x), out=P.slot_to_tid(x)))
            return x
        out = P.make_or_get_slot(n)
        P.emit(node_cls(x=P.slot_to_tid(x), out=P.slot_to_tid(out)))
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (in-place table-driven unary op)."
    return handler


# Register in-place variants (e.g. aten.exp_) for every unary op MLX handles that
# has an aten in-place overload. REINPLACEABLE_UNARY_BASE_NAMES is the source of
# truth consumed by passes.py to build the reinplace pass's op set, so MLX has
# full control over exactly which ops get reinplaced (handlers exist for all of
# them, and nothing else — e.g. index_put is never included).
REINPLACEABLE_UNARY_BASE_NAMES: List[str] = []
for _target, _node_cls, _op_name in _UNARY_OPS:
    _base = _op_name.split(".")[-1]
    _ip_packet = getattr(torch.ops.aten, _base + "_", None)
    _ip_op = getattr(_ip_packet, "default", None) if _ip_packet is not None else None
    if _ip_op is None:
        continue
    REGISTRY.register(target=[_ip_op])(
        _make_inplace_unary_handler(_node_cls, _op_name + "_")
    )
    REINPLACEABLE_UNARY_BASE_NAMES.append(_base)


def _inplace_alias_slot(P: MLXProgramBuilder, n: Node, a) -> Optional[Slot]:
    """Return ``a``'s slot if it is safe to reuse it as ``n``'s output (out == in).

    The MLX reinplace pass only emits an in-place op when the mutated operand is
    full-size and dtype-matching (the shape/dtype guard lives there, where it is
    dynamic-shape/SymInt-safe). So this handler-side check just confirms ``a`` is
    a reusable temp: ``n`` has no pre-assigned slot (not a graph output / mutable
    buffer) and ``a`` is a single-use ``Temp`` tensor. (Reusing the slot is
    runtime-correct regardless of shape — it is functional slot reuse; MLX only
    donates the buffer when sizes are compatible.) Returns None otherwise.
    """
    if P.slot_manager.get_slot(n) is not None:
        return None
    a_node = n.args[0] if n.args else None
    if not (
        isinstance(a, Slot)
        and a.id_space == IdSpace.Temp
        and isinstance(a_node, Node)
        and len(a_node.users) == 1
    ):
        return None
    return a


def _make_inplace_binary_handler(node_cls: Any, op_name: str):
    """In-place binary handler (mul_/div_, no alpha): alias out == arg0 when safe.

    Produced by the MLX reinplace pass, which already guarantees arg0 is a
    full-size, dtype-matching, single-use dead temp; the alias check here is
    defensive and also handles the graph-output fallback.
    """

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 2, 2, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        a, b = args[0], args[1]
        alias = _inplace_alias_slot(P, n, a)
        out = alias if alias is not None else P.make_or_get_slot(n)
        P.emit(node_cls(a=P.slot_to_tid(a), b=P.slot_to_tid(b), out=P.slot_to_tid(out)))
        if alias is not None:
            P.set_slot(n, alias)
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (in-place table-driven binary op)."
    return handler


def _make_inplace_addsub_handler(node_cls: Any, op_name: str):
    """In-place add_/sub_ handler: handles the alpha kwarg and aliases out == arg0.

    ``alpha`` only scales the *other* operand (arg1), so it never blocks aliasing
    arg0 (self); when ``alpha != 1`` we emit ``other * alpha`` into a temp first.
    """

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 2, 2, op_name)
        require_kwargs(P.kwargs(n), {"alpha"}, op_name)
        a, b = args[0], args[1]
        alpha = P.kwargs(n).get("alpha", 1)
        if alpha != 1:
            input_meta = n.args[0].meta.get("val")
            dtype = input_meta.dtype if input_meta is not None else torch.float32
            alpha_slot = emit_lifted_constant(P, alpha, dtype)
            _, tmp = P.make_tmp_slot()
            P.emit(
                MultiplyNode(
                    a=P.slot_to_tid(b),
                    b=P.slot_to_tid(alpha_slot),
                    out=P.slot_to_tid(tmp),
                )
            )
            b = tmp
        alias = _inplace_alias_slot(P, n, a)
        out = alias if alias is not None else P.make_or_get_slot(n)
        P.emit(node_cls(a=P.slot_to_tid(a), b=P.slot_to_tid(b), out=P.slot_to_tid(out)))
        if alias is not None:
            P.set_slot(n, alias)
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (in-place add/sub op)."
    return handler


# In-place binary handlers + the (base, overload) source of truth consumed by
# passes.py to build the binary reinplace op set. Restricted to dtype-preserving
# arithmetic Tensor overloads; the reinplace pass additionally guards that arg0
# is full-size (no broadcast) before producing these in-place ops.
REINPLACEABLE_BINARY_BASE_OVERLOADS: List[Tuple[str, str]] = []
for _ip_target, _ip_node_cls, _ip_name, _is_addsub in (
    (torch.ops.aten.add_.Tensor, AddNode, "aten.add_", True),
    (torch.ops.aten.sub_.Tensor, SubtractNode, "aten.sub_", True),
    (torch.ops.aten.mul_.Tensor, MultiplyNode, "aten.mul_", False),
    (torch.ops.aten.div_.Tensor, DivideNode, "aten.div_", False),
):
    _factory = (
        _make_inplace_addsub_handler if _is_addsub else _make_inplace_binary_handler
    )
    REGISTRY.register(target=[_ip_target])(_factory(_ip_node_cls, _ip_name))
    REINPLACEABLE_BINARY_BASE_OVERLOADS.append((_ip_name.split(".")[-1][:-1], "Tensor"))


def _make_inplace_passthrough_handler(functional_handler):
    """In-place handler that aliases out == self, then delegates to the op's
    existing functional handler.

    These functional handlers (clamp, pow, gelu, relu, leaky_relu, hardtanh)
    obtain their output slot via ``P.make_or_get_slot(n)`` and write it with the
    last op they emit. By pre-binding ``n``'s slot to the dead ``self`` temp
    before delegating, that final write becomes in-place (out == in) and MLX can
    donate the buffer. When ``self`` is not a reusable temp (e.g. a graph
    output), no pre-bind happens and the functional handler runs unchanged.

    The mutated ``self`` is always positional arg 0 for these ops, and every
    op emitted before the output writer only *reads* ``self``, so the in-place
    write (last) is safe. This "all reads of ``self`` happen before the final
    write to out == self" ordering is a contract on each delegated functional
    handler; the assertion below catches the easy-to-spot violation where a
    handler stops using ``n``'s slot as its output, but a handler that reads
    ``self`` *after* writing out would still silently corrupt — keep that
    invariant in mind when editing clamp/pow/gelu/relu/leaky_relu/hardtanh.
    """

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        self_slot = args[0] if args else None
        alias = _inplace_alias_slot(P, n, self_slot)
        if alias is not None:
            P.set_slot(n, alias)
        result = functional_handler(P, n)
        # When we pre-bind out == self, the delegated handler must treat that
        # slot as its output (write it last). Confirm it actually returned the
        # aliased slot; otherwise the in-place aliasing silently did nothing.
        assert alias is None or result is alias, (
            f"{getattr(functional_handler, '__name__', functional_handler)} did "
            f"not use the aliased out==self slot as its output for {n}; in-place "
            f"passthrough requires the delegated handler to write n's slot."
        )
        return result

    handler.__name__ = "_inplace_passthrough_handler"
    handler.__doc__ = "In-place passthrough (aliases out==self, delegates)."
    return handler


# ---------------------------------------------------------------------------
# Numerical checks
# ---------------------------------------------------------------------------


@REGISTRY.register(target=[torch.ops.aten.isnan.default])
def _isnan_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.isnan - check for NaN values element-wise.

    isnan(x) is equivalent to x != x (NaN is the only value not equal to itself).
    """
    args = P.args(n)
    require_args(args, 1, 1, "aten.isnan")
    require_kwargs(P.kwargs(n), set(), "aten.isnan")
    x = args[0]
    out = P.make_or_get_slot(n)
    P.emit(
        NotEqualNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.isinf.default])
def _isinf_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.isinf - check for infinite values element-wise.

    isinf(x) is equivalent to abs(x) == inf.
    """
    args = P.args(n)
    require_args(args, 1, 1, "aten.isinf")
    require_kwargs(P.kwargs(n), set(), "aten.isinf")
    x = args[0]

    # Create abs(x)
    _, abs_tmp = P.make_tmp_slot()
    P.emit(
        AbsNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(abs_tmp),
        )
    )

    # Create inf constant (float32; EqualNode handles type promotion to match input dtype)
    inf_slot = emit_lifted_constant(P, float("inf"), torch.float32)

    # Compare abs(x) == inf
    out = P.make_or_get_slot(n)
    P.emit(
        EqualNode(
            a=P.slot_to_tid(abs_tmp),
            b=P.slot_to_tid(inf_slot),
            out=P.slot_to_tid(out),
        )
    )
    return out


_BINARY_OPS: List[Tuple[List[Any], Any, str, bool]] = [
    (
        [torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar],
        MultiplyNode,
        "aten.mul",
        True,
    ),
    (
        [torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar],
        DivideNode,
        "aten.div",
        True,
    ),
    (
        [torch.ops.aten.remainder.Tensor, torch.ops.aten.remainder.Scalar],
        RemainderNode,
        "aten.remainder",
        True,
    ),
    (
        [torch.ops.aten.pow.Tensor_Tensor, torch.ops.aten.pow.Tensor_Scalar],
        PowerNode,
        "aten.pow",
        True,
    ),
    (
        [torch.ops.aten.floor_divide.default],
        FloorDivideNode,
        "aten.floor_divide",
        False,
    ),
    ([torch.ops.aten.maximum.default], MaximumNode, "aten.maximum", False),
    ([torch.ops.aten.minimum.default], MinimumNode, "aten.minimum", False),
    ([torch.ops.aten.atan2.default], Atan2Node, "aten.atan2", False),
    ([torch.ops.aten.logaddexp.default], LogAddExpNode, "aten.logaddexp", False),
    ([torch.ops.aten.logical_and.default], LogicalAndNode, "aten.logical_and", False),
    ([torch.ops.aten.logical_or.default], LogicalOrNode, "aten.logical_or", False),
    (
        [torch.ops.aten.bitwise_and.Tensor, torch.ops.aten.bitwise_and.Scalar],
        BitwiseAndNode,
        "aten.bitwise_and",
        True,
    ),
    (
        [torch.ops.aten.bitwise_or.Tensor, torch.ops.aten.bitwise_or.Scalar],
        BitwiseOrNode,
        "aten.bitwise_or",
        True,
    ),
    (
        [torch.ops.aten.bitwise_xor.Tensor, torch.ops.aten.bitwise_xor.Scalar],
        BitwiseXorNode,
        "aten.bitwise_xor",
        True,
    ),
    (
        [torch.ops.aten.lt.Tensor, torch.ops.aten.lt.Scalar],
        LessNode,
        "aten.lt",
        True,
    ),
    (
        [torch.ops.aten.le.Tensor, torch.ops.aten.le.Scalar],
        LessEqualNode,
        "aten.le",
        True,
    ),
    (
        [torch.ops.aten.gt.Tensor, torch.ops.aten.gt.Scalar],
        GreaterNode,
        "aten.gt",
        True,
    ),
    (
        [torch.ops.aten.ge.Tensor, torch.ops.aten.ge.Scalar],
        GreaterEqualNode,
        "aten.ge",
        True,
    ),
    (
        [torch.ops.aten.eq.Tensor, torch.ops.aten.eq.Scalar],
        EqualNode,
        "aten.eq",
        True,
    ),
    (
        [torch.ops.aten.ne.Tensor, torch.ops.aten.ne.Scalar],
        NotEqualNode,
        "aten.ne",
        True,
    ),
]


def _make_binary_handler(node_cls: Any, op_name: str, lift_b: bool):
    """Create a handler for a binary op: (a, b) -> node_cls(a, b, out).

    When lift_b is True, a scalar b is lifted to a 0-D tensor in eager's
    promoted dtype, or in float32 to multiply or divide float16 or bfloat16.
    """

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 2, 2, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        a, b = args[0], args[1]
        cast_back = None
        if lift_b and (not isinstance(b, Slot) or b.id_type != IdType.Tensor):
            input_meta = n.args[0].meta.get("val")
            dtype = torch.float32
            if input_meta is not None:
                # An int tensor compares with 0.5 as a float, so 0 >= 0.5 is False.
                dtype = torch.result_type(
                    input_meta, n.args[1].meta["val"] if isinstance(b, Slot) else b
                )
            if dtype == torch.float64 and n.meta["val"].dtype == torch.bool:
                # MLX has no float64. int64 compares a whole b like eager up to 2^53.
                if isinstance(b, float) and b.is_integer():
                    dtype = torch.int64
            if node_cls in (MultiplyNode, DivideNode):
                if dtype in (torch.float16, torch.bfloat16):
                    # Like eager, use a float32 scalar and round the result once.
                    cast_back, dtype = dtype, torch.float32
            b = emit_lifted_constant(P, b, dtype)
        out = P.make_or_get_slot(n)
        P.emit(node_cls(a=P.slot_to_tid(a), b=P.slot_to_tid(b), out=P.slot_to_tid(out)))
        if cast_back is not None:
            P.emit(
                AsTypeNode(
                    x=P.slot_to_tid(out),
                    out=P.slot_to_tid(out),
                    scalar_type=torch_dtype_to_scalar_type(cast_back),
                )
            )
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven binary op)."
    return handler


for _targets, _node_cls, _op_name, _lift_b in _BINARY_OPS:
    REGISTRY.register(target=_targets)(
        _make_binary_handler(_node_cls, _op_name, _lift_b)
    )


_SCALAR_INT_OPS: List[Tuple[Any, Any, str]] = [
    (operator.add, AddIntNode, "operator.add"),
    (operator.sub, SubtractIntNode, "operator.sub"),
    (operator.mul, MultiplyIntNode, "operator.mul"),
    (operator.floordiv, FloorDivideIntNode, "operator.floordiv"),
    (operator.mod, ModIntNode, "operator.mod"),
]


def _make_scalar_int_handler(node_cls: Any, op_name: str):
    """Create a handler for a scalar int op: (a, b) -> node_cls(a, b, out)."""

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 2, 2, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        a, b = args
        out = P.make_or_get_slot(n)
        P.emit(
            node_cls(
                a=P.to_int_or_vid(a),
                b=P.to_int_or_vid(b),
                out=P.slot_to_vid(out),
            )
        )
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven scalar int op)."
    return handler


for _target, _node_cls, _op_name in _SCALAR_INT_OPS:
    REGISTRY.register(target=[_target])(_make_scalar_int_handler(_node_cls, _op_name))


@REGISTRY.register(target=[operator.neg])
def _operator_neg_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    # operator.neg -> multiply by -1, reusing MultiplyIntNode.
    args = P.args(n)
    require_args(args, 1, 1, "operator.neg")
    require_kwargs(P.kwargs(n), set(), "operator.neg")
    (a,) = args
    out = P.make_or_get_slot(n)
    P.emit(
        MultiplyIntNode(
            a=P.to_int_or_vid(a), b=P.to_int_or_vid(-1), out=P.slot_to_vid(out)
        )
    )
    return out


_REDUCTION_OPS: List[Tuple[List[Any], Any, str, int]] = [
    (
        [torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default],
        SumNode,
        "aten.sum",
        4,
    ),
    ([torch.ops.aten.mean.dim, torch.ops.aten.mean.default], MeanNode, "aten.mean", 4),
    (
        [torch.ops.aten.prod.dim_int, torch.ops.aten.prod.default],
        ProdNode,
        "aten.prod",
        4,
    ),
    ([torch.ops.aten.amax.default], MaxNode, "aten.amax", 3),
    ([torch.ops.aten.amin.default], MinNode, "aten.amin", 3),
    ([torch.ops.aten.any.dim, torch.ops.aten.any.default], AnyNode, "aten.any", 3),
    ([torch.ops.aten.all.dim, torch.ops.aten.all.default], AllNode, "aten.all", 3),
]


def _make_reduction_handler(node_cls: Any, op_name: str, max_args: int):
    """Create a handler for a reduction op: x -> node_cls(x, out, axes, keepdims)."""

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, 1, max_args, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        x = args[0]
        axes, keepdim = normalize_reduction_dim(args)
        out = P.make_or_get_slot(n)
        P.emit(
            node_cls(
                x=P.slot_to_tid(x), out=P.slot_to_tid(out), axes=axes, keepdims=keepdim
            )
        )
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven reduction op)."
    return handler


for _targets, _node_cls, _op_name, _max_args in _REDUCTION_OPS:
    REGISTRY.register(target=_targets)(
        _make_reduction_handler(_node_cls, _op_name, _max_args)
    )


_FULL_OPS: List[Tuple[List[Any], str, Optional[float]]] = [
    ([torch.ops.aten.full.default], "aten.full", None),
    ([torch.ops.aten.zeros.default], "aten.zeros", 0.0),
    ([torch.ops.aten.ones.default], "aten.ones", 1.0),
]


def _make_full_handler(op_name: str, fixed_fill: Optional[float]):
    """Create a handler for full/zeros/ones: shape -> a tensor of v in dtype."""

    has_fill_arg = fixed_fill is None
    n_args = 2 if has_fill_arg else 1

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, n_args, n_args, op_name)
        kwargs = P.kwargs(n)
        require_kwargs(kwargs, {"dtype", "layout", "device", "pin_memory"}, op_name)
        require_contiguous_format(layout=kwargs.get("layout"), op_name=op_name)

        shape = args[0]
        shape_iovs = [P.to_int_or_vid(d) for d in shape]
        v = args[1] if has_fill_arg else fixed_fill
        dtype = n.meta["val"].dtype
        out = P.make_or_get_slot(n)
        # Of the dtypes MLX takes, only int64 holds ints a double cannot. Add such
        # a fill to zeros as a constant: unlike a broadcast, FullNode checks the size.
        big = isinstance(v, int) and dtype == torch.int64 and float(v) != v
        full_out = P.make_tmp_slot()[1] if big else out
        P.emit(
            FullNode(
                out=P.slot_to_tid(full_out),
                shape=shape_iovs,
                v=P.to_float_or_vid(0 if big else v),
                scalar_type=torch_dtype_to_scalar_type(dtype),
            )
        )
        if big:
            fill = emit_lifted_constant(P, v, dtype)
            P.emit(
                AddNode(
                    a=P.slot_to_tid(full_out),
                    b=P.slot_to_tid(fill),
                    out=P.slot_to_tid(out),
                )
            )
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven full op)."
    return handler


for _targets, _op_name, _fixed_fill in _FULL_OPS:
    REGISTRY.register(target=_targets)(_make_full_handler(_op_name, _fixed_fill))


_FULL_LIKE_OPS: List[Tuple[List[Any], str, Optional[float]]] = [
    ([torch.ops.aten.full_like.default], "aten.full_like", None),
    ([torch.ops.aten.zeros_like.default], "aten.zeros_like", 0.0),
    ([torch.ops.aten.ones_like.default], "aten.ones_like", 1.0),
]


def _make_full_like_handler(op_name: str, fixed_fill: Optional[float]):
    """Create a handler for full_like/zeros_like/ones_like: x -> FullLikeNode(x, v, dtype)."""

    has_fill_arg = fixed_fill is None
    n_args = 2 if has_fill_arg else 1

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        require_args(args, n_args, n_args, op_name)
        kwargs = P.kwargs(n)
        require_kwargs(
            kwargs,
            {"dtype", "layout", "device", "pin_memory", "memory_format"},
            op_name,
        )
        require_contiguous_format(
            layout=kwargs.get("layout"),
            memory_format=kwargs.get("memory_format"),
            op_name=op_name,
        )

        x = args[0]
        v = (
            P.to_float_or_vid(args[1], n.meta["val"].dtype)
            if has_fill_arg
            else FloatOrVid.from_literal(fixed_fill)
        )
        dtype = n.kwargs.get("dtype")

        out = P.make_or_get_slot(n)
        P.emit(
            FullLikeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(out),
                v=v,
                scalar_type=(
                    torch_dtype_to_scalar_type(dtype) if dtype is not None else None
                ),
            )
        )
        return out

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven full_like op)."
    return handler


for _targets, _op_name, _fixed_fill in _FULL_LIKE_OPS:
    REGISTRY.register(target=_targets)(_make_full_like_handler(_op_name, _fixed_fill))


@REGISTRY.register(target=["NOOP", torch.ops.aten._assert_scalar.default])
def _noop_handler(P: MLXProgramBuilder, n: Node) -> None:
    """No-op handler for nodes that don't emit any MLX instructions."""
    return None


# Handler for auto_functionalized_v2 higher-order op
# This handles mutating ops that have been functionalized
@REGISTRY.register(target=[torch.ops.higher_order.auto_functionalized_v2])
def _auto_functionalized_v2_handler(P: MLXProgramBuilder, n: Node):
    """
    Handler for auto_functionalized_v2 higher-order op.

    auto_functionalized_v2 wraps mutating ops after functionalization.
    It returns a tuple of (token, mutated_values...).

    This handler emits the actual lowering instructions and returns a tuple
    of slots that getitem can index into.
    """
    if len(n.args) < 1:
        raise ValueError(
            f"auto_functionalized_v2 requires at least 1 arg, got {len(n.args)}"
        )

    wrapped_op = n.args[0]

    # Unknown wrapped op - not supported
    raise NotImplementedError(
        f"auto_functionalized_v2 wrapping '{wrapped_op}' is not supported."
    )


@REGISTRY.register(target=[torch.ops.aten.linear.default])
def _linear_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 3, "aten.linear")
    require_kwargs(P.kwargs(n), set(), "aten.linear")
    x, w = args[0], args[1]
    b = args[2] if len(args) > 2 else None
    out = P.make_or_get_slot(n)

    # Transpose weight: linear(x, w) = x @ w.T
    _, w_t = P.make_tmp_slot()
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(w),
            out=P.slot_to_tid(w_t),
            perm=[1, 0],
        )
    )

    P.emit(
        AddmmNode(
            mat1=P.slot_to_tid(x),
            mat2=P.slot_to_tid(w_t),
            out=P.slot_to_tid(out),
            bias=P.slot_to_tid(b) if b else None,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.addmm.default])
def _addmm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle addmm: self + (mat1 @ mat2).

    addmm(self, mat1, mat2, *, beta=1, alpha=1) computes:
        beta * self + alpha * (mat1 @ mat2)

    This is typically the result of decomposing linear(x, w, b) in Edge IR:
        permute(w) -> addmm(b, x, permuted_w)

    For the common case where beta=1 and alpha=1, this is equivalent to:
        mat1 @ mat2 + self

    We use AddmmNode which calls matmul directly (no transposition needed).
    """
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 3, 3, "aten.addmm")
    require_kwargs(kwargs, {"beta", "alpha"}, "aten.addmm")
    bias, mat1, mat2 = args[0], args[1], args[2]

    beta = kwargs.get("beta", 1)
    alpha = kwargs.get("alpha", 1)

    out = P.make_or_get_slot(n)

    # Emit AddmmNode with alpha and beta parameters
    P.emit(
        AddmmNode(
            mat1=P.slot_to_tid(mat1),
            mat2=P.slot_to_tid(mat2),
            out=P.slot_to_tid(out),
            bias=P.slot_to_tid(bias),
            alpha=float(alpha),
            beta=float(beta),
        )
    )
    return out


@REGISTRY.register(
    target=[
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.matmul.default,
    ]
)
def _mm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle mm/bmm/matmul: matrix multiplication without bias.

    All three ops compute matrix products with different dimension expectations:
    - mm: 2D x 2D
    - bmm: 3D x 3D (batched)
    - matmul: arbitrary dimensions (NumPy semantics)

    MLX's matmul handles all cases, so we emit AddmmNode with bias=None.
    """
    args = P.args(n)
    require_args(args, 2, 2, "aten.mm/bmm/matmul")
    require_kwargs(P.kwargs(n), set(), "aten.mm/bmm/matmul")
    mat1, mat2 = args[0], args[1]

    out = P.make_or_get_slot(n)

    P.emit(
        AddmmNode(
            mat1=P.slot_to_tid(mat1),
            mat2=P.slot_to_tid(mat2),
            out=P.slot_to_tid(out),
            bias=None,
        )
    )
    return out


@REGISTRY.register(
    target=[
        torch.ops.aten.view.default,
        torch.ops.aten.view_copy.default,
        torch.ops.aten.reshape.default,
    ]
)
def _view_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.view")
    require_kwargs(P.kwargs(n), set(), "aten.view")
    x, shape = args
    out = P.make_or_get_slot(n)

    shape_iovs = [P.to_int_or_vid(s) for s in shape]
    P.emit(
        ReshapeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            shape=shape_iovs,
        )
    )
    return out


@REGISTRY.register(
    target=[
        torch.ops.aten.clone.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.alias_copy.default,
    ]
)
def _clone_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "aten.clone")
    require_kwargs(kwargs, {"memory_format"}, "aten.clone")
    require_contiguous_format(
        memory_format=kwargs.get("memory_format"),
        op_name="aten.clone",
    )
    (x,) = args
    out = P.make_or_get_slot(n)
    P.emit(
        ContiguousNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.copy.default])
def _copy_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.copy - copy data from src to self.

    Schema: aten::copy(Tensor self, Tensor src, bool non_blocking=False) -> Tensor
    In functionalized Edge IR, this returns a copy of src (args[1]).
    """
    args = P.args(n)
    require_args(args, 2, 2, "aten.copy")
    require_kwargs(P.kwargs(n), {"non_blocking"}, "aten.copy")
    src = args[1]
    out = P.make_or_get_slot(n)
    P.emit(
        ContiguousNode(
            x=P.slot_to_tid(src),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[exir_ops.edge.dim_order_ops._clone_dim_order.default])
def _dim_order_clone_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    # dim_order_ops._clone_dim_order(Tensor self, *, bool non_blocking=False, int[]? dim_order=None) -> Tensor
    # This is essentially a contiguous/clone operation for memory layout
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "dim_order_ops._clone_dim_order")
    require_kwargs(
        kwargs, {"non_blocking", "dim_order"}, "dim_order_ops._clone_dim_order"
    )
    require_contiguous_format(
        dim_order=kwargs.get("dim_order"),
        op_name="dim_order_ops._clone_dim_order",
    )
    x = args[0]
    out = P.make_or_get_slot(n)
    P.emit(
        ContiguousNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
        )
    )
    return out


# Handle Edge IR's dim_order_ops._to_dim_order_copy (dtype conversion)
# This is what x.to(dtype) becomes after to_edge() transformation
@REGISTRY.register(target=[exir_ops.edge.dim_order_ops._to_dim_order_copy.default])
def _dim_order_copy_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    # dim_order_ops._to_dim_order_copy(Tensor self, *, ScalarType? dtype=None, ...)
    # If dtype is specified, this is a dtype conversion (use AsTypeNode)
    # If dtype is None/same, this is just a memory layout copy (use ContiguousNode)
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "dim_order_ops._to_dim_order_copy")
    require_kwargs(
        kwargs,
        {"dtype", "device", "layout", "non_blocking", "dim_order"},
        "dim_order_ops._to_dim_order_copy",
    )
    require_contiguous_format(
        layout=kwargs.get("layout"),
        dim_order=kwargs.get("dim_order"),
        op_name="dim_order_ops._to_dim_order_copy",
    )
    x = args[0]
    out = P.make_or_get_slot(n)

    dtype = kwargs.get("dtype")
    if dtype is not None:
        # Dtype conversion
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(out),
                scalar_type=torch_dtype_to_scalar_type(dtype),
            )
        )
    else:
        # No dtype change, just memory layout (contiguous)
        P.emit(
            ContiguousNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(out),
            )
        )
    return out


@REGISTRY.register(target=[torch.ops.aten._to_copy.default])
def _to_copy_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten._to_copy - lower-level dtype/device conversion."""
    # aten._to_copy(Tensor self, *, ScalarType? dtype=None, ...)
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "aten._to_copy")
    require_kwargs(
        kwargs, {"dtype", "device", "layout", "memory_format"}, "aten._to_copy"
    )
    require_contiguous_format(
        layout=kwargs.get("layout"),
        memory_format=kwargs.get("memory_format"),
        op_name="aten._to_copy",
    )
    x = args[0]
    out = P.make_or_get_slot(n)

    dtype = kwargs.get("dtype")
    if dtype is not None:
        # Dtype conversion
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(out),
                scalar_type=torch_dtype_to_scalar_type(dtype),
            )
        )
    else:
        # No dtype change, just copy (use contiguous)
        P.emit(
            ContiguousNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(out),
            )
        )
    return out


@REGISTRY.register(target=[torch.ops.aten.embedding.default])
def _embedding_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 3, "aten.embedding")
    # "padding_idx", "scale_grad_by_freq", "sparse" are training only args
    # and ignored
    require_kwargs(
        P.kwargs(n), {"padding_idx", "scale_grad_by_freq", "sparse"}, "aten.embedding"
    )
    w, x = args[0], args[1]
    # padding_idx (args[2] if present) is ignored - only affects gradients
    # Unlike eager, a bad id does not raise: TakeNode clamps it on the device,
    # so a negative id counts from the end. Non-empty ids into a table without
    # rows still raise.
    out = P.make_or_get_slot(n)
    P.emit(
        TakeNode(
            x=P.slot_to_tid(w),
            index=IntOrVidOrTid.from_tid(P.slot_to_tid(x)),
            out=P.slot_to_tid(out),
            axis=0,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar])
def _add_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.add.Tensor: a + alpha * b."""
    args = P.args(n)
    require_args(args, 2, 2, "aten.add.Tensor")
    require_kwargs(P.kwargs(n), {"alpha"}, "aten.add.Tensor")
    a, b = args
    # b and alpha take the output dtype, as int64 + 0.5 gives a float in eager.
    out_meta = n.meta.get("val")
    dtype = out_meta.dtype if out_meta is not None else torch.float32
    if not isinstance(b, Slot):
        b = emit_lifted_constant(P, b, dtype)
    alpha = P.kwargs(n).get("alpha", 1)
    if alpha != 1:
        alpha_slot = emit_lifted_constant(P, alpha, dtype)
        _, tmp = P.make_tmp_slot()
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(b),
                b=P.slot_to_tid(alpha_slot),
                out=P.slot_to_tid(tmp),
            )
        )
        b = tmp
    out = P.make_or_get_slot(n)
    P.emit(
        AddNode(
            a=P.slot_to_tid(a),
            b=P.slot_to_tid(b),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.div.Tensor_mode])
def _div_tensor_mode_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.div.Tensor_mode with rounding mode."""
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 2, 2, "aten.div.Tensor_mode")
    require_kwargs(kwargs, {"rounding_mode"}, "aten.div.Tensor_mode")
    out = P.make_or_get_slot(n)
    a = args[0]
    b = args[1]
    rounding_mode = kwargs.get("rounding_mode", None)

    # Handle scalar b by creating a constant tensor
    if not isinstance(b, Slot):
        b = P.make_or_get_constant(
            f"_scalar_{b}", torch.tensor([b], dtype=n.meta["val"].dtype)
        )

    # Handle scalar a
    if not isinstance(a, Slot):
        a = P.make_or_get_constant(
            f"_scalar_{a}", torch.tensor([a], dtype=n.meta["val"].dtype)
        )

    if rounding_mode == "trunc":
        raise NotImplementedError(
            "aten.div.Tensor_mode with rounding_mode='trunc' is not supported. "
            "MLX does not have a truncate operation."
        )
    elif rounding_mode == "floor":
        P.emit(
            FloorDivideNode(
                a=P.slot_to_tid(a),
                b=P.slot_to_tid(b),
                out=P.slot_to_tid(out),
            )
        )
    else:
        # rounding_mode is None - true division
        P.emit(
            DivideNode(
                a=P.slot_to_tid(a),
                b=P.slot_to_tid(b),
                out=P.slot_to_tid(out),
            )
        )
    return out


@REGISTRY.register(target=[torch.ops.aten._softmax.default])
def _softmax_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle softmax: computes softmax along the specified dimension.

    aten._softmax(self, dim, half_to_float) computes:
        softmax(self, axis=dim)

    The half_to_float parameter is for type conversion and is ignored for MLX.
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten._softmax")
    require_kwargs(P.kwargs(n), set(), "aten._softmax")
    x, dim, _ = args[0], args[1], args[2]  # half_to_float is unused for MLX

    out = P.make_or_get_slot(n)

    # Emit SoftmaxNode with the specified axis
    P.emit(
        SoftmaxNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axis=dim,
            precise=False,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.gelu.default])
def _gelu_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "aten.gelu")
    require_kwargs(kwargs, {"approximate"}, "aten.gelu")
    (x,) = args
    # GELU approximate mode: 'none' (default) or 'tanh'
    approximate = kwargs.get("approximate", "none")
    out = P.make_or_get_slot(n)
    P.emit(
        GeluNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            approximate=approximate,
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.permute.default, torch.ops.aten.permute_copy.default]
)
def _permute_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.permute")
    require_kwargs(P.kwargs(n), set(), "aten.permute")
    x, dims = args
    out = P.make_or_get_slot(n)
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            perm=list(dims),
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.transpose.int, torch.ops.aten.transpose_copy.int]
)
def _transpose_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 3, 3, "aten.transpose")
    require_kwargs(P.kwargs(n), set(), "aten.transpose")
    x, dim0, dim1 = args
    perm = list(range(len(n.meta["val"].shape)))
    perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
    out = P.make_or_get_slot(n)
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            perm=perm,
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.slice.Tensor, torch.ops.aten.slice_copy.Tensor]
)
def _slice_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 4, 5, "aten.slice")
    require_kwargs(P.kwargs(n), set(), "aten.slice")
    x, dim, start, stop = args[0], args[1], args[2], args[3]
    step = args[4] if len(args) > 4 else 1
    if start is None:
        start = 0
    require_static_int(step, "step", "aten.slice")
    assert step >= 1, f"aten.slice: step must be >= 1, got {step}"
    out = P.make_or_get_slot(n)
    P.emit(
        SliceNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axis=P.to_int_or_vid(dim),
            start=P.to_int_or_vid(start),
            stop=P.to_int_or_vid(stop),
            step=step,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.narrow.default])
def _narrow_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """
    Handle narrow(input, dim, start, length) -> slice(input, dim, start, start+length).

    This is needed for KV cache updates with dynamic positions where narrow
    is preferred over slice syntax for better torch.export compatibility.
    """
    args = P.args(n)
    require_args(args, 4, 4, "aten.narrow")
    require_kwargs(P.kwargs(n), set(), "aten.narrow")
    x, dim, start, length = args
    out = P.make_or_get_slot(n)

    # Convert narrow (start, length) to slice (start, end)
    # The end is start + length
    start_iov = P.to_int_or_vid(start)
    length_iov = P.to_int_or_vid(length)

    # For stop = start + length, we need to emit an ADD_SCALAR if either is a Vid
    if isinstance(start_iov, IntOrVid) and start_iov.vid is not None:
        # start is a Vid, need to add at runtime
        if isinstance(length_iov, IntOrVid) and length_iov.vid is not None:
            # Both are Vids - emit add to compute stop
            _, stop_slot = P.make_tmp_value_slot()
            stop_vid = P.slot_to_vid(stop_slot)
            P.emit(
                AddIntNode(
                    a=start_iov.vid,
                    b=length_iov.vid,
                    out=stop_vid,
                )
            )
            stop_iov = IntOrVid(int64=None, vid=stop_vid)
        else:
            # start is Vid, length is int - emit add scalar
            _, stop_slot = P.make_tmp_value_slot()
            stop_vid = P.slot_to_vid(stop_slot)
            P.emit(
                AddIntNode(
                    a=start_iov.vid,
                    b=(
                        length_iov.int64
                        if isinstance(length_iov, IntOrVid)
                        else length_iov
                    ),
                    out=stop_vid,
                )
            )
            stop_iov = IntOrVid(int64=None, vid=stop_vid)
    elif isinstance(length_iov, IntOrVid) and length_iov.vid is not None:
        # length is Vid, start is int - emit add scalar
        start_val = start_iov.int64 if isinstance(start_iov, IntOrVid) else start_iov
        _, stop_slot = P.make_tmp_value_slot()
        stop_vid = P.slot_to_vid(stop_slot)
        P.emit(
            AddIntNode(
                a=length_iov.vid,
                b=start_val,
                out=stop_vid,
            )
        )
        stop_iov = IntOrVid(int64=None, vid=stop_vid)
    else:
        # Both are concrete ints
        start_val = start_iov.int64 if isinstance(start_iov, IntOrVid) else start_iov
        length_val = (
            length_iov.int64 if isinstance(length_iov, IntOrVid) else length_iov
        )
        stop_iov = IntOrVid(int64=start_val + length_val, vid=None)

    P.emit(
        SliceNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axis=P.to_int_or_vid(dim),
            start=start_iov,
            stop=stop_iov,
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.unsqueeze.default, torch.ops.aten.unsqueeze_copy.default]
)
def _unsqueeze_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.unsqueeze")
    require_kwargs(P.kwargs(n), set(), "aten.unsqueeze")
    x, dim = args
    out = P.make_or_get_slot(n)
    P.emit(
        ExpandDimsNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.squeeze.dims, torch.ops.aten.squeeze_copy.dims]
)
def _squeeze_dims_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle squeeze operation for specific dimensions.

    Removes dimensions of size 1 from the tensor at specified positions.
    """
    args = P.args(n)
    require_args(args, 2, 2, "aten.squeeze.dims")
    require_kwargs(P.kwargs(n), set(), "aten.squeeze.dims")
    x, dims = args
    out = P.make_or_get_slot(n)

    dims_list = list(dims) if dims is not None else None

    P.emit(
        SqueezeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            dims=dims_list,
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.squeeze.default, torch.ops.aten.squeeze_copy.default]
)
def _squeeze_default_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle squeeze operation without specified dimensions.

    Removes all dimensions of size 1 from the tensor.
    """
    args = P.args(n)
    require_args(args, 1, 1, "aten.squeeze.default")
    require_kwargs(P.kwargs(n), set(), "aten.squeeze.default")
    (x,) = args
    out = P.make_or_get_slot(n)

    P.emit(
        SqueezeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            dims=None,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.cat.default])
def _cat_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle concatenation of a list of tensors.

    Concatenates tensors along a specified dimension.
    All tensors must have the same shape except in the concatenating dimension.
    """
    args = P.args(n)
    require_args(args, 1, 2, "aten.cat")
    require_kwargs(P.kwargs(n), set(), "aten.cat")
    # aten.cat.default signature: cat(Tensor[] tensors, int dim=0) -> Tensor
    # args can be (tensors_list,) or (tensors_list, dim)
    tensors_list = args[0]
    dim = args[1] if len(args) > 1 else 0

    out = P.make_or_get_slot(n)

    # Convert list of tensor slots to list of Tids
    tensor_tids = [P.slot_to_tid(t) for t in tensors_list]

    # dim is typically an int
    axis = dim if dim is not None else 0

    P.emit(
        ConcatenateNode(
            tensors=tensor_tids,
            out=P.slot_to_tid(out),
            axis=axis,
        )
    )
    return out


@REGISTRY.register(
    target=[
        torch.ops.aten.split_with_sizes.default,
        torch.ops.aten.split_with_sizes_copy.default,
    ]
)
def _split_with_sizes_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle split_with_sizes operation.

    Splits a tensor into chunks with specified sizes along a dimension.
    Returns a tuple of output slots that getitem can extract from.

    PyTorch: split_with_sizes(x, [2, 3, 4], dim=1)
    MLX: split(x, indices=[2, 5], axis=1)  # indices are cumulative positions
    """
    args = P.args(n)
    require_args(args, 2, 3, "aten.split_with_sizes")
    require_kwargs(P.kwargs(n), set(), "aten.split_with_sizes")
    x = args[0]
    sizes = args[1]
    dim = args[2] if len(args) > 2 else 0  # dim has default value of 0

    # Convert sizes to IntOrVid (supports both static ints and dynamic Vids)
    sizes_int_or_vid = [P.to_int_or_vid(s) for s in sizes]

    axis = dim if dim is not None else 0

    # Create output slots for multi-output operation
    # make_or_get_slots automatically creates slots based on node.meta["val"]
    output_slots = P.make_or_get_slots(n)

    # Emit SplitNode with all output slots
    P.emit(
        SplitNode(
            x=P.slot_to_tid(x),
            outs=[P.slot_to_tid(s) for s in output_slots],
            sizes=sizes_int_or_vid,
            axis=axis,
        )
    )

    # Return tuple of slots - getitem will extract individual elements
    return output_slots


def _resolve_sorted_indices_flag(P: MLXProgramBuilder, sorted_indices):
    """Convert a gather_mm/gather_qmm ``sorted_indices`` arg to an IntOrVid for
    the ``sorted_indices_flag`` schema field. Accepts either a static bool
    (legacy call sites) or a 0-d runtime tensor (Slot) carrying 0/1.

    Slot results are memoized on the builder (keyed by slot identity):
    _moe_gather_inputs_handler pre-seeds the memo with the shape-derived
    condition Vid, so the common MoE case reads the flag without emitting an
    ItemIntNode (and without its device sync); otherwise a single ItemIntNode
    is emitted per distinct flag tensor and reused by every consumer.
    """
    from executorch.backends.mlx.serialization.mlx_graph_schema import (
        IntOrVid,
        ItemIntNode,
    )

    if not isinstance(sorted_indices, Slot):
        return IntOrVid.from_literal(1 if sorted_indices else 0)

    memo = getattr(P, "_sorted_indices_flag_memo", None)
    if memo is None:
        memo = P._sorted_indices_flag_memo = {}
    cached = memo.get(id(sorted_indices))
    if cached is not None:
        return cached

    _, item_slot = P.make_tmp_value_slot()
    P.emit(ItemIntNode(x=P.slot_to_tid(sorted_indices), out=P.slot_to_vid(item_slot)))
    flag = P.to_int_or_vid(item_slot)
    memo[id(sorted_indices)] = flag
    return flag


@REGISTRY.register(target=[torch.ops.mlx.gather_mm.default])
def _gather_mm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle mlx::gather_mm — fused gather + matmul for MoE experts."""
    from executorch.backends.mlx.serialization.mlx_graph_schema import GatherMmNode

    args = P.args(n)
    kwargs = P.kwargs(n)

    a = args[0]
    b = args[1]
    rhs_indices = args[2] if len(args) > 2 else kwargs.get("rhs_indices")
    lhs_indices = args[3] if len(args) > 3 else kwargs.get("lhs_indices")
    sorted_indices = args[4] if len(args) > 4 else kwargs.get("sorted_indices")
    sorted_indices_iov = _resolve_sorted_indices_flag(P, sorted_indices)

    out = P.make_or_get_slot(n)
    P.emit(
        GatherMmNode(
            a=P.slot_to_tid(a),
            b=P.slot_to_tid(b),
            out=P.slot_to_tid(out),
            lhs_indices=P.slot_to_tid(lhs_indices) if lhs_indices is not None else None,
            rhs_indices=P.slot_to_tid(rhs_indices) if rhs_indices is not None else None,
            sorted_indices=False,
            sorted_indices_flag=sorted_indices_iov,
        )
    )
    return out


@REGISTRY.register_support_check(target=[torch.ops.mlx.gather_qmm.default])
def _gather_qmm_supported(P: MLXProgramBuilder, n: Node) -> bool:
    """Whether _gather_qmm_handler can repack these expert weights.

    Mirrors the to_mlx_qparams asserts against the [E, out, in] weight's
    metadata rather than the weight itself -- MoE experts are the largest
    constants in the model, so repacking them just to answer a support query is
    the most expensive way to ask.
    """
    w_node = n.args[1] if len(n.args) > 1 else None
    if not isinstance(w_node, Node):
        return False
    w = w_node.meta.get("val", None)
    if w is None or w.dim() != 3:
        return False
    cols = w.shape[-1]
    if not isinstance(cols, int):
        return False
    bits = n.args[8] if len(n.args) > 8 else n.kwargs.get("bits", 4)
    if w.dtype == torch.uint8:
        # Prepacked nibbles are viewed straight to uint32, two values per byte.
        return bits == 4 and cols % 4 == 0
    return w.dtype == torch.int8 and (cols * bits) % 32 == 0


@REGISTRY.register(target=[torch.ops.mlx.gather_qmm.default])
def _gather_qmm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle mlx::gather_qmm — fused gather + dequant + matmul for quantized MoE experts.

    Converts TorchAO quantization format to MLX format (unsigned + biases)
    and emits a GatherQmmNode.
    """
    from executorch.backends.mlx.serialization.mlx_graph_schema import GatherQmmNode

    args = P.args(n)
    kwargs = P.kwargs(n)

    x = args[0]
    w_node = n.args[1]  # Need the original node for constant lookup
    scales_node = n.args[2]
    biases_node = n.args[3] if len(n.args) > 3 else n.kwargs.get("biases")
    rhs_indices = args[4] if len(args) > 4 else kwargs.get("rhs_indices")
    lhs_indices = args[5] if len(args) > 5 else kwargs.get("lhs_indices")
    transpose = args[6] if len(args) > 6 else kwargs.get("transpose", True)
    group_size = args[7] if len(args) > 7 else kwargs.get("group_size", 32)
    bits = args[8] if len(args) > 8 else kwargs.get("bits", 4)
    mode = args[9] if len(args) > 9 else kwargs.get("mode", "affine")
    sorted_indices = args[10] if len(args) > 10 else kwargs.get("sorted_indices")
    sorted_indices_iov = _resolve_sorted_indices_flag(P, sorted_indices)

    # Convert quantized weights to MLX format
    w_target, w_data = P.get_placeholder_target_and_tensor(w_node)
    _, scale_data = P.get_placeholder_target_and_tensor(scales_node)
    zp_target = None
    zp_data = None
    if biases_node is not None:
        zp_target, zp_data = P.get_placeholder_target_and_tensor(biases_node)

    # Reshape 3D [E, out, in] to 2D for to_mlx_qparams, then reshape back.
    # Packed int4 experts store qdata as uint8 [E, out, in//2] (two 4-bit values
    # per byte); unpacked experts store int8 [E, out, in]. Detect via dtype and
    # let to_mlx_qparams take the prepacked (view -> uint32) fast path so packed
    # weights never expand to int8 during lowering.
    prepacked = w_data.dtype == torch.uint8
    orig_shape = w_data.shape
    E, out_dim = orig_shape[0], orig_shape[1]
    w_2d = w_data.reshape(E * out_dim, -1)
    s_2d = scale_data.reshape(E * out_dim, -1)
    zp_2d = (
        zp_data.reshape(E * out_dim, -1)
        if zp_data is not None
        else torch.zeros_like(s_2d, dtype=torch.int8)
    )

    Q, B = to_mlx_qparams(w_2d, s_2d, zp_2d, bits, prepacked=prepacked)
    Q = Q.reshape(E, out_dim, -1)
    B = B.reshape(E, out_dim, -1)

    packed_slot = P.make_or_get_constant(f"{w_target}_to_packed", Q)
    scale_slot = P.slot_map([scales_node])[0]
    biases_slot = P.make_or_get_constant(f"{zp_target or w_target}_to_biases", B)

    out = P.make_or_get_slot(n)
    P.emit(
        GatherQmmNode(
            x=P.slot_to_tid(x),
            w=P.slot_to_tid(packed_slot),
            scales=P.slot_to_tid(scale_slot),
            out=P.slot_to_tid(out),
            biases=P.slot_to_tid(biases_slot),
            lhs_indices=P.slot_to_tid(lhs_indices) if lhs_indices is not None else None,
            rhs_indices=P.slot_to_tid(rhs_indices) if rhs_indices is not None else None,
            transpose=transpose,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=False,
            sorted_indices_flag=sorted_indices_iov,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.mlx.moe_gather_inputs.default])
def _moe_gather_inputs_handler(P: MLXProgramBuilder, n: Node):
    """Lowering for mlx::moe_gather_inputs. Mirrors the moe_gather_inputs
    eager reference (custom_ops.py) branch-for-branch: emit_sorted for the
    N > sort_cutoff case, emit_unsorted otherwise. emit_if_else requires both
    branches to write the same fixed output slots, so each branch's final
    producer targets out_slots directly (no IdCopy indirection).
    """
    from executorch.backends.mlx.serialization.mlx_graph_schema import (
        ARangeNode,
        ArgsortNode,
        AsTypeNode,
        FloatOrVid,
        FloorDivideNode,
        FullNode,
        IntOrVid,
        IntOrVidOrTid,
        RepeatNode,
        ReshapeNode,
        TakeNode,
    )

    args = P.args(n)
    x, expert_indices = args[0], args[1]
    top_k = args[2]  # static int
    sort_cutoff = args[3]  # static int, consulted here at emission
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            f"moe_gather_inputs: top_k must be a static int >= 1, got {top_k!r}"
        )
    if not isinstance(sort_cutoff, int) or sort_cutoff < 1:
        raise ValueError(
            f"moe_gather_inputs: sort_cutoff must be a static int >= 1, got {sort_cutoff!r}"
        )

    out_slots = P.make_or_get_slots(n)  # (x_input, idx, sort_experts, inv_order)

    m_iov = emit_shape(P, n.args[0], x, end_dim=1)[0]  # M = N (token count)
    int32_st = torch_dtype_to_scalar_type(torch.int32)

    def emit_flag(value: int) -> None:
        # 0-d int32 flag written straight into out_slots[2].
        P.emit(
            FullNode(
                shape=[],
                v=FloatOrVid.from_literal(float(value)),
                scalar_type=int32_st,
                out=P.slot_to_tid(out_slots[2]),
            )
        )

    def emit_sorted():
        # Mirror eager: flat = expert_indices.flatten() before argsort.
        # Argsorting a [N, top_k] tensor on axis=0 sorts columns independently
        # and yields the wrong permutation / output layout.
        _, flat_slot = P.make_tmp_slot()
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(expert_indices),
                out=P.slot_to_tid(flat_slot),
                shape=[IntOrVid.from_literal(-1)],
            )
        )

        # MLX argsort returns uint32; cast to int32 like eager (.to(torch.int32)).
        _, order_u_slot = P.make_tmp_slot()
        P.emit(
            ArgsortNode(
                x=P.slot_to_tid(flat_slot), out=P.slot_to_tid(order_u_slot), axis=0
            )
        )
        _, order_slot = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(order_u_slot),
                out=P.slot_to_tid(order_slot),
                scalar_type=int32_st,
            )
        )

        _, inv_order_u_slot = P.make_tmp_slot()
        P.emit(
            ArgsortNode(
                x=P.slot_to_tid(order_slot),
                out=P.slot_to_tid(inv_order_u_slot),
                axis=0,
            )
        )
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(inv_order_u_slot),
                out=P.slot_to_tid(out_slots[3]),
                scalar_type=int32_st,
            )
        )

        # idx = flat[order].to(int32) — the cast matches the eager reference
        # and the int32 dtype advertised by moe_gather_inputs_fake.
        _, idx_raw_slot = P.make_tmp_slot()
        P.emit(
            TakeNode(
                x=P.slot_to_tid(flat_slot),
                out=P.slot_to_tid(idx_raw_slot),
                index=IntOrVidOrTid.from_tid(P.slot_to_tid(order_slot)),
                axis=0,
            )
        )
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(idx_raw_slot),
                out=P.slot_to_tid(out_slots[1]),
                scalar_type=int32_st,
            )
        )

        top_k_const = emit_lifted_constant(P, top_k, torch.int32)
        # FloorDivideNode routes integer tensors through mlx::divide, which
        # promotes to float (at_least_float). Cast back before Take — otherwise
        # gather rejects the indices ("must be integral").
        _, row_idx_f_slot = P.make_tmp_slot()
        P.emit(
            FloorDivideNode(
                a=P.slot_to_tid(order_slot),
                b=P.slot_to_tid(top_k_const),
                out=P.slot_to_tid(row_idx_f_slot),
            )
        )
        _, row_idx_slot = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(row_idx_f_slot),
                out=P.slot_to_tid(row_idx_slot),
                scalar_type=int32_st,
            )
        )

        _, x_gathered_slot = P.make_tmp_slot()
        P.emit(
            TakeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(x_gathered_slot),
                index=IntOrVidOrTid.from_tid(P.slot_to_tid(row_idx_slot)),
                axis=0,
            )
        )
        P.emit(
            ExpandDimsNode(
                x=P.slot_to_tid(x_gathered_slot),
                out=P.slot_to_tid(out_slots[0]),
                axis=-2,
            )
        )

        emit_flag(1)

    def emit_unsorted():
        _, x_rep_slot = P.make_tmp_slot()
        P.emit(
            RepeatNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(x_rep_slot),
                repeats=IntOrVid.from_literal(top_k),
                axis=0,
            )
        )
        P.emit(
            ExpandDimsNode(
                x=P.slot_to_tid(x_rep_slot),
                out=P.slot_to_tid(out_slots[0]),
                axis=-2,
            )
        )

        # idx = expert_indices.flatten().to(int32) — mirror the eager
        # reference: [N, top_k] -> [N*top_k], int32. Passing the unflattened
        # 2-D tensor through would break gather_mm's index broadcasting for
        # 1 < N <= sort_cutoff and diverge from the fake's advertised meta.
        _, idx_flat_slot = P.make_tmp_slot()
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(expert_indices),
                out=P.slot_to_tid(idx_flat_slot),
                shape=[IntOrVid.from_literal(-1)],
            )
        )
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(idx_flat_slot),
                out=P.slot_to_tid(out_slots[1]),
                scalar_type=int32_st,
            )
        )

        emit_flag(0)

        # Identity permutation (inverse of no-reorder). Semantically correct
        # for unsorted, and safe if scatter ever takes the sorted branch:
        # Take(down, arange) is a no-op instead of crashing on empty(0).
        nk_iov = emit_product(P, [m_iov, IntOrVid.from_literal(top_k)])
        P.emit(
            ARangeNode(
                out=P.slot_to_tid(out_slots[3]),
                start=IntOrVid.from_literal(0),
                stop=nk_iov,
                step=IntOrVid.from_literal(1),
                scalar_type=int32_st,
            )
        )

    # cond = (M - 1) // sort_cutoff: 0 (-> else/unsorted) for M <= sort_cutoff,
    # >= 1 (-> then/sorted) for M > sort_cutoff. The IfNode rule is nonzero ->
    # then. If M is a compile-time literal, both fold and emit_if_else picks
    # one branch — no IfNode emitted.
    cond = emit_floordiv(
        P,
        emit_sub_int(P, m_iov, IntOrVid.from_literal(1)),
        IntOrVid.from_literal(sort_cutoff),
    )

    # Seed the sorted_indices_flag memo: cond has the same truthiness as the
    # 0-d flag tensor in out_slots[2], so downstream gather_mm/gather_qmm and
    # moe_scatter_outputs can consume it as an IntOrVid directly instead of
    # each emitting an ItemIntNode (which forces a device sync per read).
    memo = getattr(P, "_sorted_indices_flag_memo", None)
    if memo is None:
        memo = P._sorted_indices_flag_memo = {}
    memo[id(out_slots[2])] = cond

    # The flag reaches consumers through operator.getitem, whose handler copies
    # the tuple element into a fresh slot (IdCopyNode) rather than aliasing it.
    # Seed the memo under those slots too, so gather_mm/gather_qmm and
    # moe_scatter_outputs resolve the flag without emitting an ItemIntNode --
    # and, under static shapes, fold their IfNode away entirely (the property
    # the static test configs assert).
    for user in n.users:
        if (
            user.target is operator.getitem
            and len(user.args) > 1
            and user.args[1] == 2
            and len(user.users) > 0
        ):
            memo[id(P.make_or_get_slot(user))] = cond

    emit_if_else(P, cond, emit_sorted, emit_unsorted)
    return out_slots


@REGISTRY.register(target=[torch.ops.mlx.moe_scatter_outputs.default])
def _moe_scatter_outputs_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Lowering for mlx::moe_scatter_outputs. down [N*top_k, 1, H] -> squeeze
    -> (gather if sorted) -> reshape [N, top_k, H]. The sorted/unsorted
    condition comes from _resolve_sorted_indices_flag: a memoized shape-derived
    Vid when sort_experts was produced by moe_gather_inputs (folding both ops
    onto the same branch under static shapes), an ItemIntNode otherwise.
    """
    from executorch.backends.mlx.serialization.mlx_graph_schema import (
        IntOrVid,
        IntOrVidOrTid,
        ReshapeNode,
        SqueezeNode,
        TakeNode,
    )

    args = P.args(n)
    down, sort_experts, inv_order = args[0], args[1], args[2]
    top_k = args[3]  # static int
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            f"moe_scatter_outputs: top_k must be a static int >= 1, got {top_k!r}"
        )

    out_slot = P.make_or_get_slot(n)

    _, down_sq_slot = P.make_tmp_slot()
    P.emit(
        SqueezeNode(x=P.slot_to_tid(down), out=P.slot_to_tid(down_sq_slot), dims=[-2])
    )

    cond = _resolve_sorted_indices_flag(P, sort_experts)

    n_top_k_iov = emit_shape(P, n.args[0], down, end_dim=1)[0]  # N * top_k
    n_iov = emit_floordiv(P, n_top_k_iov, IntOrVid.from_literal(top_k))

    def emit_then():  # prefill: scatter back
        _, gathered_slot = P.make_tmp_slot()
        P.emit(
            TakeNode(
                x=P.slot_to_tid(down_sq_slot),
                out=P.slot_to_tid(gathered_slot),
                index=IntOrVidOrTid.from_tid(P.slot_to_tid(inv_order)),
                axis=0,
            )
        )
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(gathered_slot),
                out=P.slot_to_tid(out_slot),
                shape=[n_iov, IntOrVid.from_literal(top_k), IntOrVid.from_literal(-1)],
            )
        )

    def emit_else():  # decode: no scatter
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(down_sq_slot),
                out=P.slot_to_tid(out_slot),
                shape=[n_iov, IntOrVid.from_literal(top_k), IntOrVid.from_literal(-1)],
            )
        )

    emit_if_else(P, cond, emit_then, emit_else)
    return out_slot


@REGISTRY.register(
    target=[torch.ops.aten.split.Tensor, torch.ops.aten.split_copy.Tensor]
)
def _split_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle split operation with uniform chunk size.

    Splits a tensor into chunks of a given size along a dimension.
    The last chunk may be smaller if the dimension does not divide evenly.

    PyTorch: split(x, split_size, dim=0)

    We pass [split_size] to the interpreter, which computes the actual
    chunk sizes based on the tensor dimension.
    """
    args = P.args(n)
    require_args(args, 2, 3, "aten.split")
    require_kwargs(P.kwargs(n), set(), "aten.split")
    x = args[0]
    split_size = args[1]
    dim = args[2] if len(args) > 2 else 0

    axis = dim if dim is not None else 0
    if axis < 0:
        x_meta = n.args[0].meta.get("val")
        if x_meta is None:
            raise RuntimeError("split: missing tensor metadata for negative axis")
        axis += len(x_meta.shape)

    # Create output slots for multi-output operation
    output_slots = P.make_or_get_slots(n)

    # Emit SplitNode - interpreter computes actual chunk sizes from split_size
    P.emit(
        SplitNode(
            x=P.slot_to_tid(x),
            outs=[P.slot_to_tid(s) for s in output_slots],
            sizes=[P.to_int_or_vid(split_size)],
            axis=axis,
        )
    )

    return output_slots


@REGISTRY.register(target=[torch.ops.aten.repeat.default])
def _repeat_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.repeat")
    require_kwargs(P.kwargs(n), set(), "aten.repeat")
    x, reps = args

    # Convert reps to IntOrVid (supports both static ints and dynamic Vids)
    reps_int_or_vid = [P.to_int_or_vid(r) for r in reps]

    out = P.make_or_get_slot(n)
    P.emit(
        TileNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            reps=reps_int_or_vid,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.roll.default])
def _roll_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 3, "aten.roll")
    require_kwargs(P.kwargs(n), set(), "aten.roll")
    x = args[0]
    shifts_arg = args[1]
    dims_arg = args[2] if len(args) > 2 else []

    shifts = [shifts_arg] if isinstance(shifts_arg, int) else list(shifts_arg)
    dims: List[int] = [dims_arg] if isinstance(dims_arg, int) else list(dims_arg)

    # Flat roll (torch.roll with dims=[]) would require reshape + roll +
    # reshape at the graph level. Not yet supported; Swin-style usage always
    # passes explicit dims.
    if not dims:
        raise NotImplementedError(
            "aten.roll without dims (flat roll) is not supported by the MLX "
            "delegate yet."
        )
    if len(shifts) != len(dims):
        raise ValueError(
            f"aten.roll: shifts and dims must have the same length, got "
            f"shifts={shifts} (len={len(shifts)}) dims={dims} (len={len(dims)})"
        )
    require_static_ints(dims, "dims", "aten.roll")

    out = P.make_or_get_slot(n)
    P.emit(
        RollNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            shift=[P.to_int_or_vid(s) for s in shifts],
            axes=dims,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.index_copy.default])
def _index_copy_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """index_copy into a new tensor, leaving `dst` as it was.

    The INDEX_COPY pattern writes in place when `dst` is a buffer the method
    mutates; anything else lands here. For a mutated user input, the result is
    then written back to the input by the delegate or by the method.
    """
    args = P.args(n)
    require_args(args, 4, 4, "aten.index_copy.default")
    require_kwargs(P.kwargs(n), set(), "aten.index_copy.default")
    dst, axis, indices, update = args
    require_static_int(axis, "dim", "aten.index_copy.default")
    # The runtime takes a 1-D index into a tensor with at least one dim, and a
    # source of the same rank; ATen also allows 0-d ones, which stay off the
    # delegate.
    dst_rank = n.args[0].meta["val"].dim()
    if (
        dst_rank == 0
        or n.args[2].meta["val"].dim() != 1
        or n.args[3].meta["val"].dim() != dst_rank
    ):
        raise NotImplementedError(
            "aten.index_copy.default needs a 1-D index and a source of the "
            "destination's rank, into a tensor of rank >= 1"
        )
    out = P.make_or_get_slot(n)
    P.emit(
        IndexCopyNode(
            dst=P.slot_to_tid(dst),
            update=P.slot_to_tid(update),
            indices=P.slot_to_tid(indices),
            out=P.slot_to_tid(out),
            axis=axis,
        )
    )
    return out


def _constant_mask_as_positions(
    P: MLXProgramBuilder, n: Node, non_none: List[Tuple[int, Slot, Any]]
) -> List[Tuple[int, Slot, Any]]:
    """Replace a constant boolean index of aten.index.Tensor with its positions.

    The MLX runtime gathers only with integer indices. A boolean mask that is
    a constant of the program, used as the only index, becomes one integer
    index per mask dimension. Any other boolean index is refused, so the CPU
    runs it.
    """
    masks = [
        (axis, idx)
        for axis, idx, val in non_none
        if isinstance(val, torch.Tensor) and val.dtype == torch.bool
    ]
    if not masks:
        return non_none
    axis, mask = masks[0]
    mask_node = n.args[1][axis]
    # The partitioner sees parameters and persistent buffers as fake tensors,
    # so only a mask in ep.constants has values it can read.
    if (
        len(non_none) > 1
        or mask.id_space != IdSpace.Constant
        or (target := P.get_placeholder_target(mask_node)) not in P.ep.constants
    ):
        raise NotImplementedError(
            "aten.index.Tensor: the MLX runtime gathers only with integer "
            "indices, so only a constant boolean mask used as the only index "
            "is lowered"
        )
    value = P.ep.constants[target]
    if not value.any():
        raise NotImplementedError(
            "aten.index.Tensor: an all-false mask selects nothing, and the MLX "
            "runtime cannot write an empty output"
        )
    return [
        (
            axis + i,
            P.make_or_get_constant(f"{target}_positions_{i}", positions),
            positions,
        )
        for i, positions in enumerate(value.nonzero(as_tuple=True))
    ]


@REGISTRY.register(target=[torch.ops.aten.index.Tensor])
def _index_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.index.Tensor - x[idx] and x[i, j] with index tensors.

    Unlike eager, a bad index does not raise: the runtime clamps it to
    [-size, size - 1]. A negative index counts from the end, as in eager. An
    empty indexed axis still raises unless an index is empty.
    """
    args = P.args(n)
    require_args(args, 2, 2, "aten.index.Tensor")
    require_kwargs(P.kwargs(n), set(), "aten.index.Tensor")
    x, idx_list = args
    if not isinstance(idx_list, list) or len(idx_list) == 0:
        raise ValueError(
            f"aten.index.Tensor requires a list of index tensors, "
            f"got {type(idx_list)}"
        )

    x_meta = n.args[0].meta.get("val")
    x_ndim = len(x_meta.shape) if x_meta is not None else None

    # Filter out None indices and track which axes they correspond to
    non_none = [
        (i, idx, n.args[1][i].meta.get("val"))
        for i, idx in enumerate(idx_list)
        if idx is not None
    ]

    if len(non_none) == 0:
        raise ValueError("aten.index.Tensor: all indices are None")

    non_none = _constant_mask_as_positions(P, n, non_none)

    if len(non_none) == 1:
        axis, idx, _ = non_none[0]
        out = P.make_or_get_slot(n)
        P.emit(
            TakeNode(
                x=P.slot_to_tid(x),
                index=IntOrVidOrTid.from_tid(P.slot_to_tid(idx)),
                out=P.slot_to_tid(out),
                axis=axis,
            )
        )
        return out

    # Multi-index: use GatherNode (maps to mlx::gather)
    if x_meta is None or x_ndim is None:
        raise ValueError(
            "aten.index.Tensor with multiple indices requires input shape metadata"
        )

    indices = [P.slot_to_tid(idx) for _, idx, _ in non_none]
    axes = [i for i, _, _ in non_none]

    # slice_sizes: 1 for indexed axes, full static size for non-indexed axes.
    indexed_axes = set(axes)
    slice_sizes = []
    for dim in range(x_ndim):
        if dim in indexed_axes:
            slice_sizes.append(1)
        else:
            dim_size = x_meta.shape[dim]
            if not isinstance(dim_size, int):
                raise ValueError(
                    f"aten.index.Tensor: non-indexed dimension {dim} has dynamic size "
                    f"{dim_size}, which is not supported with multi-index gather"
                )
            slice_sizes.append(dim_size)

    # Emit gather — output shape is broadcast(indices).shape + slice_sizes
    _, gather_slot = P.make_tmp_slot()
    P.emit(
        GatherNode(
            x=P.slot_to_tid(x),
            indices=indices,
            out=P.slot_to_tid(gather_slot),
            axes=axes,
            slice_sizes=slice_sizes,
        )
    )

    # Reshape to match aten.index.Tensor output shape, which strips the
    # trailing dimensions introduced by gather's slice_sizes.
    out_meta = n.meta.get("val")
    if out_meta is None:
        raise ValueError(
            "aten.index.Tensor: output shape metadata required for reshape after gather"
        )
    # Non-indexed sizes are static above, so symbolic output sizes belong to
    # the broadcast index shape, which leads the gather result. Read them at
    # runtime instead of adding specialization guards through int(SymInt).
    # Contiguous indexed axes keep the broadcast dimensions in place in ATen.
    leading_dims = axes[0] if axes == list(range(axes[0], axes[-1] + 1)) else 0
    # Read pre-transpose sizes; the offset maps broadcast dims back to gather axes.
    out_shape = emit_shape(P, n, gather_slot, dim_offset=-leading_dims)

    reshape_slot = gather_slot
    broadcast_ndim = len(out_meta.shape) - x_ndim + len(axes)
    broadcast_shape = out_meta.shape[leading_dims : leading_dims + broadcast_ndim]
    # Moving singleton blocks does not change element order; keep those
    # lowerings reshape-only, without extra instructions or tensor slots.
    if any(size > 1 for size in slice_sizes[:leading_dims]) and any(
        not isinstance(size, int) or size > 1 for size in broadcast_shape
    ):
        _, reshape_slot = P.make_tmp_slot()
        P.emit(
            TransposeNode(
                x=P.slot_to_tid(gather_slot),
                out=P.slot_to_tid(reshape_slot),
                perm=(
                    list(range(broadcast_ndim, broadcast_ndim + leading_dims))
                    + list(range(broadcast_ndim))
                    + list(
                        range(broadcast_ndim + leading_dims, broadcast_ndim + x_ndim)
                    )
                ),
            )
        )

    out = P.make_or_get_slot(n)
    P.emit(
        ReshapeNode(
            x=P.slot_to_tid(reshape_slot),
            out=P.slot_to_tid(out),
            shape=out_shape,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.index_select.default])
def _index_select_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.index_select: select elements along an axis using a 1D index tensor.

    index_select(input, dim, index) returns input.take(index, axis=dim).
    Unlike select (which takes a scalar index and removes the dim),
    index_select takes a tensor of indices and preserves the dim.

    Unlike eager, a bad index does not raise: the runtime clamps it to
    [-size, size - 1], so a negative index counts from the end. A non-empty
    index on an empty axis still raises.
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten.index_select")
    require_kwargs(P.kwargs(n), set(), "aten.index_select")
    x, dim, indices = args
    out = P.make_or_get_slot(n)
    P.emit(
        TakeNode(
            x=P.slot_to_tid(x),
            index=IntOrVidOrTid.from_tid(P.slot_to_tid(indices)),
            out=P.slot_to_tid(out),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.gather.default])
def _gather_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.gather: pick elements of x along dim at the index positions.

    Maps to mlx::take_along_axis, which broadcasts the index against x on the
    other axes. aten.gather instead reads only the first index.size(d) entries
    of x there, so x is sliced to the index shape first where the two differ.

    Unlike eager, a bad index does not raise. Eager rejects any index outside
    [0, size - 1]; the runtime clamps it to [-size, size - 1] instead, and a
    negative index counts from the end, so the read stays inside x. A
    non-empty gather from an empty axis still raises.
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten.gather")
    # sparse_grad only changes the backward pass.
    require_kwargs(P.kwargs(n), {"sparse_grad"}, "aten.gather")
    x, dim, index = args
    x_shape = n.args[0].meta["val"].shape
    index_shape = n.args[2].meta["val"].shape
    if len(x_shape) == 0 or len(index_shape) != len(x_shape):
        raise NotImplementedError(
            f"aten.gather: input of rank {len(x_shape)} with index of rank "
            f"{len(index_shape)} is not supported"
        )
    require_static_int(dim, "dim", "aten.gather")
    axis = dim % len(x_shape)
    for d, (x_size, index_size) in enumerate(zip(x_shape, index_shape)):
        if d == axis or statically_known_true(x_size == index_size):
            continue
        if not isinstance(index_size, int):
            raise NotImplementedError(
                f"aten.gather: index size {index_size} on dim {d} may differ "
                f"from the input size {x_size}"
            )
        _, sliced = P.make_tmp_slot()
        P.emit(
            SliceNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(sliced),
                axis=IntOrVid.from_literal(d),
                start=IntOrVid.from_literal(0),
                stop=IntOrVid.from_literal(index_size),
            )
        )
        x = sliced
    out = P.make_or_get_slot(n)
    P.emit(
        TakeAlongAxisNode(
            x=P.slot_to_tid(x),
            indices=P.slot_to_tid(index),
            out=P.slot_to_tid(out),
            axis=axis,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.slice_scatter.default])
def _slice_scatter_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.slice_scatter: return a copy of self with self[dim][start:end:step] = src."""
    args = P.args(n)
    require_args(args, 2, 6, "aten.slice_scatter")
    require_kwargs(P.kwargs(n), set(), "aten.slice_scatter")
    self_tensor = args[0]
    src = args[1]
    dim = args[2] if len(args) > 2 else 0
    start = args[3] if len(args) > 3 else 0
    end = args[4] if len(args) > 4 else None
    step = args[5] if len(args) > 5 else 1

    # If end is None, default to dim size
    if end is None:
        input_meta = n.args[0].meta.get("val")
        if input_meta is not None:
            end = input_meta.shape[dim]
        else:
            raise ValueError(
                "aten.slice_scatter: end=None requires input shape metadata"
            )

    require_static_int(step, "step", "aten.slice_scatter")
    assert step >= 1, f"aten.slice_scatter: step must be >= 1, got {step}"

    out = P.make_or_get_slot(n)
    P.emit(
        SliceUpdateNode(
            dst=P.slot_to_tid(self_tensor),
            update=P.slot_to_tid(src),
            out=P.slot_to_tid(out),
            axis=P.to_int_or_vid(dim),
            start=P.to_int_or_vid(start),
            stop=P.to_int_or_vid(end),
            step=step,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.scatter_add.default])
def _scatter_add_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.scatter_add: accumulate src into self at index positions along dim.

    scatter_add(self, dim, index, src) -> Tensor

    Maps to mlx::scatter_add_axis(a, indices, updates, axis).

    Unlike eager, a bad index does not raise: the runtime clamps it to
    [-size, size - 1], so a negative index counts from the end. A 0-d index
    raises, even where eager accepts one. Otherwise, if the axis is empty, the
    runtime returns self unchanged.
    """
    args = P.args(n)
    require_args(args, 4, 4, "aten.scatter_add")
    require_kwargs(P.kwargs(n), set(), "aten.scatter_add")
    dtype = n.meta["val"].dtype
    # MLX's Metal scatter kernels reject 8-byte element types at run time.
    if dtype.itemsize == 8:
        raise NotImplementedError(f"aten.scatter_add on {dtype} is not supported")
    x, dim, indices, src = args
    out = P.make_or_get_slot(n)
    P.emit(
        ScatterAddNode(
            x=P.slot_to_tid(x),
            indices=P.slot_to_tid(indices),
            updates=P.slot_to_tid(src),
            out=P.slot_to_tid(out),
            axis=dim,
        )
    )
    return out


def _check_scatter_inputs(n: Node) -> Tuple[torch.Tensor, torch.Tensor]:
    x_meta = n.args[0].meta.get("val")
    index_meta = n.args[2].meta.get("val")
    if x_meta is None or index_meta is None:
        raise ValueError("aten.scatter requires input and index shape metadata")
    ndim = len(x_meta.shape)
    if ndim == 0 or len(index_meta.shape) != ndim:
        raise NotImplementedError(
            f"aten.scatter: index must have the same non-zero rank as input, got "
            f"{len(index_meta.shape)} vs {ndim}"
        )
    # MLX's Metal scatter kernels reject 8-byte element types at run time.
    if x_meta.dtype.itemsize == 8:
        raise NotImplementedError(
            f"aten.scatter: {x_meta.dtype} input is not supported"
        )
    require_static_int(n.args[1], "dim", "aten.scatter")
    return x_meta, index_meta


@REGISTRY.register(target=[torch.ops.aten.scatter.src, torch.ops.aten.scatter.value])
def _scatter_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.scatter: out = self; out[index[i][j]][j] = src[i][j] for dim=0.

    scatter.src(self, dim, index, src) -> Tensor
    scatter.value(self, dim, index, value) -> Tensor

    Maps to mlx::put_along_axis(a, indices, values, axis). aten reads only the
    leading ``index.shape`` block of ``src`` and writes only the leading block
    of ``self`` on the non-scatter axes, while MLX broadcasts. So ``src`` is
    sliced to that block, and when ``self`` is larger the scatter runs on its
    leading block, which is then written back with SliceUpdateNode. A scalar
    ``value`` becomes a 0-D tensor that MLX broadcasts. With duplicate indices
    along ``dim`` aten leaves the result unspecified; MLX keeps one of the
    writes.

    Eager rejects indices outside [0, size - 1]. As for gather, the runtime
    clamps them to [-size, size - 1] and a negative index counts from the end.
    If the scatter axis is empty, the runtime returns the input unchanged.
    """
    args = P.args(n)
    require_args(args, 4, 4, "aten.scatter")
    require_kwargs(P.kwargs(n), set(), "aten.scatter")
    x, dim, index, src = args

    x_meta, index_meta = _check_scatter_inputs(n)
    dim = dim % len(x_meta.shape)

    if isinstance(src, Slot) and src.id_type == IdType.Tensor:
        src_meta = n.args[3].meta.get("val")
        if src_meta is None:
            raise ValueError("aten.scatter requires src shape metadata")
        src, _ = emit_leading_block(P, src, src_meta.shape, index, index_meta.shape)
    elif (
        isinstance(src, Slot)
        and src.id_type == IdType.SymBool
        and (src.id_space == IdSpace.Input or not P.node_info[n.args[3]].supported)
    ):
        raise NotImplementedError("aten.scatter cannot bind a boolean scalar input")
    else:
        src = emit_lifted_constant(P, src, x_meta.dtype)

    block, steps = emit_leading_block(P, x, x_meta.shape, index, index_meta.shape, dim)
    out = P.make_or_get_slot(n)
    result = P.make_tmp_slot()[1] if steps else out
    P.emit(
        PutAlongAxisNode(
            x=P.slot_to_tid(block),
            indices=P.slot_to_tid(index),
            values=P.slot_to_tid(src),
            out=P.slot_to_tid(result),
            axis=dim,
        )
    )
    for i, (dst, axis, stop) in enumerate(reversed(steps)):
        update = result
        result = out if i == len(steps) - 1 else P.make_tmp_slot()[1]
        P.emit(
            SliceUpdateNode(
                dst=P.slot_to_tid(dst),
                update=P.slot_to_tid(update),
                out=P.slot_to_tid(result),
                axis=P.to_int_or_vid(axis),
                start=P.to_int_or_vid(0),
                stop=stop,
            )
        )
    return out


@REGISTRY.register(target=[torch.ops.aten.index_put.default])
def _index_put_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.index_put: write values into self at the indexed positions.

    index_put(self, indices, values, accumulate=False) -> Tensor

    Maps to mlx::scatter, or mlx::scatter_add when accumulate is set. MLX takes
    the updates as broadcast(indices).shape followed by one slice of self. So
    the values are broadcast to the shape self[indices] has in PyTorch, the
    index dimensions are moved to the front, and a unit dimension is inserted
    for each indexed axis.

    Unlike eager, an out-of-range index does not raise: the runtime clamps it
    to the first or last slice so the write stays inside self. If an indexed
    axis is empty, the runtime returns self unchanged.
    """
    args = P.args(n)
    require_args(args, 3, 4, "aten.index_put")
    require_kwargs(P.kwargs(n), set(), "aten.index_put")
    x, indices, values = args[:3]
    accumulate = args[3] if len(args) > 3 else False
    dtype = n.meta["val"].dtype
    # MLX's Metal scatter kernels reject 8-byte element types at run time.
    if dtype.itemsize == 8:
        raise NotImplementedError(f"aten.index_put on {dtype} is not supported")
    if accumulate and dtype == torch.bool:
        raise NotImplementedError("aten.index_put with accumulate on bool")

    index_vals = [i.meta["val"] for i in n.args[1] if i is not None]
    axes = [d for d, i in enumerate(n.args[1]) if i is not None]
    if not axes:
        raise NotImplementedError("aten.index_put: all indices are None")
    if any(i.dtype not in (torch.int32, torch.int64) for i in index_vals):
        raise NotImplementedError(
            "aten.index_put: only int32 and int64 index tensors are supported"
        )

    # PyTorch puts the index dimensions where the indexed axes were when those
    # axes are adjacent, and in front otherwise.
    x_shape = list(n.args[0].meta["val"].shape)
    index_shape = list(torch.broadcast_shapes(*(i.shape for i in index_vals)))
    rest = [size for d, size in enumerate(x_shape) if d not in axes]
    lead = axes[0] if axes == list(range(axes[0], axes[-1] + 1)) else 0
    target = rest[:lead] + index_shape + rest[lead:]

    values_shape = list(n.args[2].meta["val"].shape)
    offset = len(target) - len(values_shape)
    if offset or not all(
        statically_known_true(v == t) for v, t in zip(values_shape, target)
    ):
        shape = []
        for d, size in enumerate(target):
            if d >= offset and statically_known_true(values_shape[d - offset] == size):
                shape.append(IntOrVid.from_literal(-1))
            elif isinstance(size, int):
                shape.append(IntOrVid.from_literal(size))
            else:
                raise NotImplementedError(
                    f"aten.index_put: cannot broadcast values to dynamic size {size}"
                )
        _, broadcast = P.make_tmp_slot()
        P.emit(
            BroadcastToNode(
                x=P.slot_to_tid(values),
                out=P.slot_to_tid(broadcast),
                shape=shape,
            )
        )
        values = broadcast

    if lead and index_shape:
        index_ndim = len(index_shape)
        _, transposed = P.make_tmp_slot()
        P.emit(
            TransposeNode(
                x=P.slot_to_tid(values),
                out=P.slot_to_tid(transposed),
                perm=list(range(lead, lead + index_ndim))
                + list(range(lead))
                + list(range(lead + index_ndim, len(target))),
            )
        )
        values = transposed

    for axis in axes:
        _, expanded = P.make_tmp_slot()
        P.emit(
            ExpandDimsNode(
                x=P.slot_to_tid(values),
                out=P.slot_to_tid(expanded),
                axis=len(index_shape) + axis,
            )
        )
        values = expanded

    out = P.make_or_get_slot(n)
    P.emit(
        ScatterNode(
            x=P.slot_to_tid(x),
            indices=[P.slot_to_tid(i) for i in indices if i is not None],
            updates=P.slot_to_tid(values),
            out=P.slot_to_tid(out),
            axes=axes,
            reduce="sum" if accumulate else "none",
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.select.int, torch.ops.aten.select_copy.int])
def _select_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """
    Handle aten.select_copy.int - select a single index along a dimension.

    select_copy(input, dim, index) returns input[..., index, ...] where the
    indexing happens at dimension `dim`. The selected dimension is removed.

    Maps to MLX's take(array, int index, axis) which also removes the dimension.
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten.select_copy.int")
    require_kwargs(P.kwargs(n), set(), "aten.select_copy.int")
    x, dim, index = args
    out = P.make_or_get_slot(n)
    P.emit(
        TakeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            index=P.to_int_or_vid_or_tid(index),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.sym_size.int])
def _sym_size_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.sym_size.int")
    require_kwargs(P.kwargs(n), set(), "aten.sym_size.int")
    a, dim = args
    out = P.make_or_get_slot(n)
    P.emit(
        SymSizeNode(
            a=P.slot_to_tid(a),
            dim=dim,
            out=P.slot_to_vid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.item.default])
def _item_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    # A boolean scatter fill can stay in the delegate as 0 or 1. Other
    # SymBool users cannot pass a BoolValueSlot across a delegate boundary.
    val = n.meta["val"]
    if isinstance(val, torch.SymBool):
        for user in n.users:
            if P.node_info[user].handler == REGISTRY.get_noop_handler():
                continue
            if (
                user.op != "call_function"
                or get_aten_target_normalized(user.target)
                != torch.ops.aten.scatter.value
            ):
                raise NotImplementedError("boolean item requires scatter.value users")
            # A CPU scatter would make this item a delegate output.
            _check_scatter_inputs(user)
    elif not isinstance(val, torch.SymInt):
        raise ValueError("item requires a SymInt or a boolean scatter fill")
    args = P.args(n)
    require_args(args, 1, 1, "aten.item")
    require_kwargs(P.kwargs(n), set(), "aten.item")
    (x,) = args
    out = P.make_or_get_slot(n)
    P.emit(
        ItemIntNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_vid(out),
        )
    )
    return out


@REGISTRY.register(target=[operator.getitem])
def _getitem_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """
    Handle getitem(tuple, idx) - extracts element from a tuple of slots.

    The source tuple comes from ops that return multiple values (like
    auto_functionalized_v2). Those handlers return tuples of slots,
    and we just ID_COPY the selected element to a new output slot.
    """
    args = P.args(n)
    require_args(args, 2, 2, "operator.getitem")
    require_kwargs(P.kwargs(n), set(), "operator.getitem")
    a, idx = args
    out = P.make_or_get_slot(n)
    # When the multi-output parent is left outside the partition, the partitioner
    # feeds this getitem the already-selected element as a single boundary-input
    # Slot (not the source tuple). In that case forward it directly.
    src = a[idx] if isinstance(a, (tuple, list)) else a
    P.emit(
        IdCopyNode(
            x=P.slot_to_tid(src),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.layer_norm.default])
def _layer_norm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 5, "aten.layer_norm")
    require_kwargs(P.kwargs(n), set(), "aten.layer_norm")
    x, shape = args[0:2]
    if len(shape) > 1:
        raise ValueError(
            "LayerNorm is only supported when normalizing over the last dimension"
        )
    w = args[2] if len(args) > 2 else None
    bias = args[3] if len(args) > 3 else None
    eps = args[4] if len(args) > 4 else 1e-5

    out = P.make_or_get_slot(n)
    P.emit(
        LayerNormNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            weight=P.slot_to_tid(w) if w else None,
            bias=P.slot_to_tid(bias) if bias else None,
            eps=eps,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.native_layer_norm.default])
def _native_layer_norm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle native_layer_norm which returns (output, mean, rstd).

    Only the normalized output (index 0) is computed via fast::layer_norm;
    mean and rstd (indices 1 and 2) are needed only for backward.
    """
    # Verify mean/rstd outputs are unused — we only compute the normalized output.
    unsupported = used_getitem_indices(n) & {1, 2}
    if unsupported:
        raise ValueError(
            f"native_layer_norm outputs {unsupported} (mean/rstd) are used, "
            "but only the normalized output (index 0) is supported"
        )

    args = P.args(n)
    require_args(args, 2, 5, "aten.native_layer_norm")
    require_kwargs(P.kwargs(n), set(), "aten.native_layer_norm")
    x, shape = args[0:2]
    if len(shape) > 1:
        raise ValueError(
            "LayerNorm is only supported when normalizing over the last dimension"
        )
    w = args[2] if len(args) > 2 else None
    bias = args[3] if len(args) > 3 else None
    eps = args[4] if len(args) > 4 else 1e-5

    # native_layer_norm returns (output, mean, rstd) — allocate all 3 slots
    output_slots = P.make_or_get_slots(n)

    P.emit(
        LayerNormNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(output_slots[0]),
            weight=P.slot_to_tid(w) if w else None,
            bias=P.slot_to_tid(bias) if bias else None,
            eps=eps,
        )
    )
    return output_slots


@REGISTRY.register(target=[torch.ops.aten.native_group_norm.default])
def _native_group_norm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle native_group_norm which returns (output, mean, rstd).

    Group norm normalizes each group of ``C / group`` channels together with all
    of their spatial positions, so reshaping the input to
    ``(N * group, (C / group) * HxW)`` puts exactly that set on the last axis and
    lets fast::layer_norm compute the normalization as a single fused kernel.

    The affine parameters are applied afterwards on the original shape rather
    than being passed to layer_norm: group norm's weight and bias are per
    channel, while layer_norm's are per normalized element, so the two only
    coincide when every group holds a single channel.

    Only the normalized output (index 0) is computed; mean and rstd (indices 1
    and 2) are needed only for backward.
    """
    unsupported = used_getitem_indices(n) & {1, 2}
    if unsupported:
        raise ValueError(
            f"native_group_norm outputs {unsupported} (mean/rstd) are used, "
            "but only the normalized output (index 0) is supported"
        )

    args = P.args(n)
    require_args(args, 8, 8, "aten.native_group_norm")
    require_kwargs(P.kwargs(n), set(), "aten.native_group_norm")
    x, weight, bias, N, C, HxW, group, eps = args

    for name, value in (("N", N), ("C", C), ("group", group)):
        if not isinstance(value, int):
            raise ValueError(
                f"aten.native_group_norm requires a static {name}, got {value!r}"
            )

    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("aten.native_group_norm requires input shape metadata")
    x_ndim = len(x_meta.shape)
    orig_shape = emit_shape(P, n.args[0], x)
    normalized_width = emit_product(
        P,
        [IntOrVid.from_literal(C // group), P.to_int_or_vid(HxW)],
    )

    # native_group_norm returns (output, mean, rstd) -- allocate all 3 slots
    output_slots = P.make_or_get_slots(n)
    out = output_slots[0]

    _, flat = P.make_tmp_slot()
    P.emit(
        ReshapeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(flat),
            shape=[
                IntOrVid.from_literal(N * group),
                normalized_width,
            ],
        )
    )

    _, normed = P.make_tmp_slot()
    P.emit(
        LayerNormNode(
            x=P.slot_to_tid(flat),
            out=P.slot_to_tid(normed),
            weight=None,
            bias=None,
            eps=eps,
        )
    )

    if weight is None and bias is None:
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(normed),
                out=P.slot_to_tid(out),
                shape=orig_shape,
            )
        )
        return output_slots

    _, restored = P.make_tmp_slot()
    P.emit(
        ReshapeNode(
            x=P.slot_to_tid(normed),
            out=P.slot_to_tid(restored),
            shape=orig_shape,
        )
    )

    # Broadcast the per-channel affine over the batch and spatial dimensions.
    affine_shape = [IntOrVid.from_literal(1), IntOrVid.from_literal(C)] + [
        IntOrVid.from_literal(1)
    ] * (x_ndim - 2)

    cur = restored
    if weight is not None:
        _, weight_bc = P.make_tmp_slot()
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(weight),
                out=P.slot_to_tid(weight_bc),
                shape=affine_shape,
            )
        )
        if bias is None:
            scaled = out
        else:
            _, scaled = P.make_tmp_slot()
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(cur),
                b=P.slot_to_tid(weight_bc),
                out=P.slot_to_tid(scaled),
            )
        )
        cur = scaled

    if bias is not None:
        _, bias_bc = P.make_tmp_slot()
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(bias),
                out=P.slot_to_tid(bias_bc),
                shape=affine_shape,
            )
        )
        P.emit(
            AddNode(
                a=P.slot_to_tid(cur),
                b=P.slot_to_tid(bias_bc),
                out=P.slot_to_tid(out),
            )
        )

    return output_slots


def _nearest_source_indices(in_size: int, out_size: int, scale: Optional[float]):
    """Source index per output position for nearest-neighbour resampling.

    Mirrors aten's compute_scales_value + nearest_neighbor_compute_source_index:
    the step is ``1 / scale`` when an explicit scale factor was given and
    ``in_size / out_size`` otherwise, and the index is truncated then clamped to
    the last input position.
    """
    step = (1.0 / scale) if scale is not None else (in_size / out_size)
    idx = (torch.arange(out_size, dtype=torch.float64) * step).to(torch.int64)
    return torch.clamp(idx, max=in_size - 1).to(torch.int32)


@REGISTRY.register(
    target=[
        torch.ops.aten.upsample_nearest2d.vec,
        torch.ops.aten.upsample_nearest2d.default,
    ]
)
def _upsample_nearest2d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Nearest-neighbour 2D resampling as two repeats or gathers.

    Integer scale factors use repeats, which also support dynamic spatial
    dimensions. Other static shapes use gathers to cover non-integer scale
    factors and downsampling.
    """
    args = P.args(n)
    kwargs = P.kwargs(n)
    x = args[0]

    if ".vec" in str(n.target):
        require_args(args, 2, 3, "aten.upsample_nearest2d.vec")
        require_kwargs(kwargs, set(), "aten.upsample_nearest2d.vec")
        scale_factors = args[2] if len(args) > 2 else None
        if scale_factors is None:
            scales = (None, None)
        else:
            if len(scale_factors) != 2:
                raise ValueError(
                    f"aten.upsample_nearest2d.vec expects 2 scale factors, "
                    f"got {len(scale_factors)}"
                )
            scales = (scale_factors[0], scale_factors[1])
    else:
        require_args(args, 2, 4, "aten.upsample_nearest2d")
        require_kwargs(kwargs, set(), "aten.upsample_nearest2d")
        scales = (
            args[2] if len(args) > 2 else None,
            args[3] if len(args) > 3 else None,
        )

    x_meta = n.args[0].meta.get("val")
    out_meta = n.meta.get("val")
    if x_meta is None or out_meta is None:
        raise ValueError("aten.upsample_nearest2d requires input and output shapes")

    sizes = (x_meta.shape[-2], x_meta.shape[-1], out_meta.shape[-2], out_meta.shape[-1])
    if any(not isinstance(d, int) for d in sizes):
        if not all(
            isinstance(scale, (int, float)) and scale > 0 and float(scale).is_integer()
            for scale in scales
        ):
            raise ValueError(
                f"aten.upsample_nearest2d requires positive integer scale factors "
                f"for dynamic spatial sizes, got {scales}"
            )

        _, rows = P.make_tmp_slot()
        P.emit(
            RepeatNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(rows),
                repeats=IntOrVid.from_literal(int(scales[0])),
                axis=-2,
            )
        )
        out = P.make_or_get_slot(n)
        P.emit(
            RepeatNode(
                x=P.slot_to_tid(rows),
                out=P.slot_to_tid(out),
                repeats=IntOrVid.from_literal(int(scales[1])),
                axis=-1,
            )
        )
        return out

    in_h, in_w, out_h, out_w = sizes

    index_slots = []
    for axis_name, in_size, out_size, scale in (
        ("h", in_h, out_h, scales[0]),
        ("w", in_w, out_w, scales[1]),
    ):
        indices = _nearest_source_indices(in_size, out_size, scale)
        index_slots.append(
            P.make_or_get_constant(
                f"_upsample_nearest2d_{axis_name}_{in_size}_{out_size}_{scale}",
                indices,
            )
        )

    _, rows = P.make_tmp_slot()
    P.emit(
        TakeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(rows),
            index=IntOrVidOrTid.from_tid(P.slot_to_tid(index_slots[0])),
            axis=-2,
        )
    )

    out = P.make_or_get_slot(n)
    P.emit(
        TakeNode(
            x=P.slot_to_tid(rows),
            out=P.slot_to_tid(out),
            index=IntOrVidOrTid.from_tid(P.slot_to_tid(index_slots[1])),
            axis=-1,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.arange.default])
def _arange_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle arange with just stop, or (start, stop) or (start, stop, step).

    Supports both static (literal int) and dynamic (Slot from item()) values.
    """
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 3, "aten.arange")
    require_kwargs(kwargs, {"dtype", "layout", "device", "pin_memory"}, "aten.arange")
    require_contiguous_format(
        layout=kwargs.get("layout"),
        op_name="aten.arange",
    )
    if len(args) == 1:
        start = 0
        stop = args[0]
    else:
        start, stop = args[0:2]
    step = args[2] if len(args) > 2 else 1

    # arange defaults to int64 when dtype is not specified (like torch.arange)
    dtype = kwargs.get("dtype", torch.int64)
    scalar_type_val = torch_dtype_to_scalar_type(dtype)

    out = P.make_or_get_slot(n)
    P.emit(
        ARangeNode(
            out=P.slot_to_tid(out),
            start=P.to_int_or_vid(start),
            stop=P.to_int_or_vid(stop),
            step=P.to_int_or_vid(step),
            scalar_type=scalar_type_val,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.arange.start_step])
def _arange_start_step_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle arange with start, end, and step arguments.

    Supports both static (literal int) and dynamic (Slot from item()) start/stop/step.
    """
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 2, 3, "aten.arange.start_step")
    require_kwargs(
        kwargs, {"dtype", "layout", "device", "pin_memory"}, "aten.arange.start_step"
    )
    require_contiguous_format(
        layout=kwargs.get("layout"),
        op_name="aten.arange.start_step",
    )
    start = args[0]
    stop = args[1]
    step = args[2] if len(args) > 2 else 1

    # arange defaults to int64 when dtype is not specified (like torch.arange)
    dtype = kwargs.get("dtype", torch.int64)
    scalar_type_val = torch_dtype_to_scalar_type(dtype)

    out = P.make_or_get_slot(n)
    P.emit(
        ARangeNode(
            out=P.slot_to_tid(out),
            start=P.to_int_or_vid(start),
            stop=P.to_int_or_vid(stop),
            step=P.to_int_or_vid(step),
            scalar_type=scalar_type_val,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.scaled_dot_product_attention.default])
def _aten_sdpa_handler(P: MLXProgramBuilder, n: Node) -> Slot:  # noqa: C901
    op_name = "aten.scaled_dot_product_attention"
    require_args(n.args, 0, 6, op_name)
    require_kwargs(
        n.kwargs,
        {
            "query",
            "key",
            "value",
            "attn_mask",
            "dropout_p",
            "is_causal",
            "scale",
            "enable_gqa",
        },
        op_name,
    )

    def arg(index, name, default=None):
        return n.args[index] if len(n.args) > index else n.kwargs.get(name, default)

    q_node, k_node, v_node = (
        arg(i, name) for i, name in enumerate(("query", "key", "value"))
    )
    attn_mask = arg(3, "attn_mask")
    dropout_p = arg(4, "dropout_p", 0.0)
    is_causal = arg(5, "is_causal", False)
    scale = n.kwargs.get("scale")
    enable_gqa = n.kwargs.get("enable_gqa", False)
    operand_vals = [
        node.meta.get("val") if isinstance(node, Node) else None
        for node in (q_node, k_node, v_node)
    ]
    if any(not isinstance(val, torch.Tensor) or val.dim() != 4 for val in operand_vals):
        raise NotImplementedError("SDPA requires normalized rank-4 Q/K/V")
    q_val, k_val, v_val = operand_vals
    if any(
        not statically_known_true(val.shape[0] == q_val.shape[0])
        for val in (k_val, v_val)
    ):
        raise NotImplementedError("SDPA batch broadcasting is not supported")

    q_heads, k_heads, v_heads = (val.shape[1] for val in operand_vals)
    if not statically_known_true(k_heads > 0):
        raise NotImplementedError("SDPA requires positive KV heads")
    if not statically_known_true(k_heads == v_heads) or not statically_known_true(
        q_heads % k_heads == 0
    ):
        raise NotImplementedError("SDPA head counts are not supported")
    if attn_mask is not None:
        mask_val = attn_mask.meta.get("val") if isinstance(attn_mask, Node) else None
        if not isinstance(mask_val, torch.Tensor) or mask_val.dim() > 4:
            raise NotImplementedError("SDPA mask rank is not supported")

    require_static_float(dropout_p, "dropout_p", op_name)
    if dropout_p != 0.0:
        raise NotImplementedError("SDPA with dropout is not supported")
    if not isinstance(is_causal, bool) or not isinstance(enable_gqa, bool):
        raise NotImplementedError("SDPA flags must be static booleans")
    q_len, k_len = q_val.shape[-2], k_val.shape[-2]
    if is_causal and not statically_known_true(q_len <= k_len):
        raise NotImplementedError("Causal SDPA requires query length <= key length")
    if scale is None:
        scale = q_val.shape[-1] ** -0.5
    require_static_float(scale, "scale", op_name)

    q, k, v, mask = P.slot_map([q_node, k_node, v_node, attn_mask])
    inputs = [q, k, v]
    # Slicing K/V makes causal attention square, reconciling PyTorch's top-left
    # mask with MLX's bottom-right mask. Keys past the last query are never read.
    if is_causal and not statically_known_true(q_len == k_len):
        rows = emit_shape(P, q_node, q)[-2]
        for i in (1, 2):
            _, sliced = P.make_tmp_slot()
            P.emit(
                SliceNode(
                    x=P.slot_to_tid(inputs[i]),
                    out=P.slot_to_tid(sliced),
                    axis=IntOrVid.from_literal(2),
                    start=IntOrVid.from_literal(0),
                    stop=rows,
                )
            )
            inputs[i] = sliced

    out = P.make_or_get_slot(n)
    # MLX infers GQA from the Q/KV head counts; no separate flag is serialized.
    P.emit(
        SdpaNode(
            q=P.slot_to_tid(inputs[0]),
            k=P.slot_to_tid(inputs[1]),
            v=P.slot_to_tid(inputs[2]),
            out=P.slot_to_tid(out),
            scale=scale,
            mask=P.slot_to_tid(mask) if mask is not None else None,
            causal=is_causal,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.rms_norm.default])
def _aten_rms_norm_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 4, "aten.rms_norm")
    require_kwargs(P.kwargs(n), set(), "aten.rms_norm")
    x, normalized_shape = args[0], args[1]
    if len(normalized_shape) > 1:
        raise ValueError(
            "RMSNorm is only supported when normalizing over the last dimension"
        )
    w = args[2] if len(args) > 2 else None
    eps = args[3] if len(args) > 3 else 1e-5
    out = P.make_or_get_slot(n)
    P.emit(
        RMSNormNode(
            x=P.slot_to_tid(x),
            weight=P.slot_to_tid(w) if w else None,
            out=P.slot_to_tid(out),
            eps=eps,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.mlx.rope.default])
def _rope_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 3, 7, "mlx.rope")
    require_kwargs(P.kwargs(n), set(), "mlx.rope")
    x, dims, pos = args[0], args[1], args[2]
    traditional = args[3] if len(args) > 3 else False
    base = args[4] if len(args) > 4 else 500000.0
    scale = args[5] if len(args) > 5 else 1.0
    freqs = args[6] if len(args) > 6 else None
    out = P.make_or_get_slot(n)

    # pos must be a Slot (SymInt) from input_pos.item() during tracing
    # The schema supports both Vid (scalar) and Tid (tensor) for offset
    if not isinstance(pos, Slot):
        raise ValueError(
            f"RopeNode.offset must be a SymInt (traced via tensor.item()), got {type(pos)}. "
            "Make sure input_pos is a tensor and you call input_pos.item() to get a SymInt."
        )

    P.emit(
        RopeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            dims=dims,
            offset=VidOrTid.from_vid(P.slot_to_vid(pos)),
            freqs=P.slot_to_tid(freqs) if freqs else None,
            traditional=traditional,
            base=base,
            scale=scale,
        )
    )

    return out


@REGISTRY.register(target=[torch.ops.kvcache.update_and_attend.default])
def _update_and_attend_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle kvcache.update_and_attend: append this step's K/V, then attend.

    The cache itself is off-graph runtime state, so nothing about it is
    serialized: the node carries only the tensor operands plus the three
    per-call-site constants the runtime handler needs.
    """
    args = P.args(n)
    require_args(args, 7, 7, "kvcache.update_and_attend")
    require_kwargs(P.kwargs(n), set(), "kvcache.update_and_attend")
    q, k, v, position, layer_id, scale, out_dtype = args
    require_static_int(layer_id, "layer_id", "kvcache.update_and_attend")
    require_static_float(scale, "scale", "kvcache.update_and_attend")
    out = P.make_or_get_slot(n)
    P.emit(
        UpdateAndAttendNode(
            q=P.slot_to_tid(q),
            k=P.slot_to_tid(k),
            v=P.slot_to_tid(v),
            position=P.slot_to_tid(position),
            out=P.slot_to_tid(out),
            layer_id=layer_id,
            scale=float(scale),
            out_dtype=torch_dtype_to_scalar_type(out_dtype),
        )
    )
    return out


def _emit_channel_last_weight(P: MLXProgramBuilder, w_node: Node, perm: list) -> Slot:
    """Get convolution weight in channel-last format.

    If the weight is a placeholder (static parameter), permute at compile time
    and store as a constant.  If it comes from another node (e.g. dequantize
    output), emit a runtime TransposeNode instead.
    """
    if w_node.op == "placeholder":
        w_target, w_tensor = P.get_placeholder_target_and_tensor(w_node)
        return P.make_or_get_constant(
            f"{w_target}_channel_last", w_tensor.permute(perm).contiguous()
        )
    else:
        w_slot = P.slot_map([w_node])[0]
        _, w = P.make_tmp_slot()
        P.emit(
            TransposeNode(
                x=P.slot_to_tid(w_slot),
                out=P.slot_to_tid(w),
                perm=perm,
            )
        )
        return w


def _emit_conv_transpose_weight(
    P: MLXProgramBuilder, w_node: Node, groups: int, ndim: int
) -> Slot:
    """Get conv_transpose weight in MLX format, handling grouped convolutions.

    PyTorch conv_transpose weight shape: [C_in, C_out/G, *K]
    MLX expects:                         [C_out, *K, C_in/G]

    For groups=1, a simple permute suffices (C_in==C_in/G, C_out/G==C_out).
    For groups>1, we need reshape-permute-reshape to rearrange the group dim:
      [C_in, C_out/G, *K] -> [G, C_in/G, C_out/G, *K]
                           -> [G, C_out/G, *K, C_in/G]
                           -> [C_out, *K, C_in/G]
    """
    if groups == 1:
        # Simple permute: [C_in, C_out, *K] -> [C_out, *K, C_in]
        # e.g. 1D: [1, 2, 0], 2D: [1, 2, 3, 0], 3D: [1, 2, 3, 4, 0]
        perm = list(range(1, ndim + 2)) + [0]
        return _emit_channel_last_weight(P, w_node, perm)

    # Grouped: need reshape-permute-reshape at compile time
    if w_node.op != "placeholder":
        raise ValueError(
            f"conv_transpose with groups > 1 requires static weights, "
            f"got dynamic weight from {w_node.op}"
        )

    w_target, w_tensor = P.get_placeholder_target_and_tensor(w_node)
    c_in = w_tensor.shape[0]
    c_out_per_g = w_tensor.shape[1]
    kernel_shape = list(w_tensor.shape[2:])
    c_in_per_g = c_in // groups

    # [C_in, C_out/G, *K] -> [G, C_in/G, C_out/G, *K]
    w = w_tensor.reshape([groups, c_in_per_g, c_out_per_g] + kernel_shape)
    # [G, C_in/G, C_out/G, *K] -> [G, C_out/G, *K, C_in/G]
    # perm: [0, 2, 3, ..., ndim+1, 1]
    perm = [0, 2] + list(range(3, ndim + 3)) + [1]
    w = w.permute(perm).contiguous()
    # [G, C_out/G, *K, C_in/G] -> [C_out, *K, C_in/G]
    c_out = groups * c_out_per_g
    w = w.reshape([c_out] + kernel_shape + [c_in_per_g])

    return P.make_or_get_constant(f"{w_target}_channel_last", w)


def _emit_conv_bias(
    P: MLXProgramBuilder, bias: Optional[Slot], tmp: Slot, ndim: int
) -> None:
    """Reshape conv bias to channel-last broadcast shape and add to tmp in-place.

    After the convolution the activation is in channel-last layout, so the bias
    (shape ``[C_out]``) must be reshaped to ``[1, …, 1, -1]`` with *ndim*
    dimensions before being added.  Does nothing when *bias* is ``None``.
    """
    if bias is None:
        return
    _, tmp2 = P.make_tmp_slot()
    shape = [IntOrVid.from_literal(1)] * (ndim - 1) + [IntOrVid.from_literal(-1)]
    P.emit(
        ReshapeNode(
            x=P.slot_to_tid(bias),
            out=P.slot_to_tid(tmp2),
            shape=shape,
        )
    )
    P.emit(
        AddNode(
            a=P.slot_to_tid(tmp),
            b=P.slot_to_tid(tmp2),
            out=P.slot_to_tid(tmp),
        )
    )


def _emit_conv(
    P: MLXProgramBuilder,
    n: Node,
    x_node: Node,
    w_node: Node,
    bias_node,
    stride: list,
    padding: list,
    dilation: list,
    groups: int,
    ndim: int,
) -> Slot:
    """Shared logic for regular convolution emission.

    Handles weight transform, input/output transposition, bias, and node emission
    for all spatial dimensions (1D, 2D, 3D).

    Weight: [C_out, C_in/G, *K] -> [C_out, *K, C_in/G]
    Input: (N, C, *spatial) -> (N, *spatial, C)
    Output: (N, *spatial, C) -> (N, C, *spatial)
    """
    if ndim == 3 and groups != 1:
        raise ValueError(
            "conv3d with groups != 1 is not supported by MLX. " f"Got groups={groups}."
        )

    # Permutation: channels-first [N, C, *spatial] <-> channels-last [N, *spatial, C]
    ch_first_to_last = [0] + list(range(2, ndim + 2)) + [1]
    ch_last_to_first = [0, ndim + 1] + list(range(1, ndim + 1))

    # Weight: [C_out, C_in/G, *K] -> [C_out, *K, C_in/G] (same permutation)
    w = _emit_channel_last_weight(P, w_node, ch_first_to_last)

    x, bias = P.slot_map([x_node, bias_node])

    _, tmp = P.make_tmp_slot()
    P.emit(
        TransposeNode(x=P.slot_to_tid(x), out=P.slot_to_tid(tmp), perm=ch_first_to_last)
    )

    if ndim == 1:
        P.emit(
            Conv1DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride=stride[0],
                padding=padding[0],
                dilation=dilation[0],
                groups=groups,
            )
        )
    elif ndim == 2:
        P.emit(
            Conv2DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride_h=stride[0],
                stride_w=stride[1],
                padding_h=padding[0],
                padding_w=padding[1],
                dilation_h=dilation[0],
                dilation_w=dilation[1],
                groups=groups,
            )
        )
    elif ndim == 3:
        P.emit(
            Conv3DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride_d=stride[0],
                stride_h=stride[1],
                stride_w=stride[2],
                padding_d=padding[0],
                padding_h=padding[1],
                padding_w=padding[2],
                dilation_d=dilation[0],
                dilation_h=dilation[1],
                dilation_w=dilation[2],
                groups=groups,
            )
        )

    _emit_conv_bias(P, bias, tmp, ndim=ndim + 2)

    out = P.make_or_get_slot(n)
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(tmp), out=P.slot_to_tid(out), perm=ch_last_to_first
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.conv1d.default])
def _conv1d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv1d: (input, weight, bias, stride, padding, dilation, groups)."""
    require_args(n.args, 2, 7, "aten.conv1d")
    require_kwargs(P.kwargs(n), set(), "aten.conv1d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1
    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else 1, 1, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else 0, 1, 0)
    dilation = _normalize_conv_param(n.args[5] if len(n.args) > 5 else 1, 1, 1)
    return _emit_conv(
        P, n, x_node, w_node, bias_node, stride, padding, dilation, groups, ndim=1
    )


@REGISTRY.register(target=[torch.ops.aten.conv2d.default])
def _conv2d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv2d: (input, weight, bias, stride, padding, dilation, groups)."""
    require_args(n.args, 2, 7, "aten.conv2d")
    require_kwargs(P.kwargs(n), set(), "aten.conv2d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1
    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else [1, 1], 2, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else [0, 0], 2, 0)
    dilation = _normalize_conv_param(n.args[5] if len(n.args) > 5 else [1, 1], 2, 1)
    return _emit_conv(
        P, n, x_node, w_node, bias_node, stride, padding, dilation, groups, ndim=2
    )


@REGISTRY.register(target=[torch.ops.aten.conv3d.default])
def _conv3d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv3d: (input, weight, bias, stride, padding, dilation, groups)."""
    require_args(n.args, 2, 7, "aten.conv3d")
    require_kwargs(P.kwargs(n), set(), "aten.conv3d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1
    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else [1, 1, 1], 3, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else [0, 0, 0], 3, 0)
    dilation = _normalize_conv_param(n.args[5] if len(n.args) > 5 else [1, 1, 1], 3, 1)
    return _emit_conv(
        P, n, x_node, w_node, bias_node, stride, padding, dilation, groups, ndim=3
    )


def _emit_conv_transpose(
    P: MLXProgramBuilder,
    n: Node,
    x_node: Node,
    w_node: Node,
    bias_node,
    stride: list,
    padding: list,
    dilation: list,
    output_padding: list,
    groups: int,
    ndim: int,
) -> Slot:
    """Shared logic for transposed convolution emission.

    Handles weight transform, input/output transposition, bias, and node emission
    for all spatial dimensions. Called by both the specific conv_transpose handlers
    and the unified aten.convolution.default handler.
    """
    if ndim == 3 and groups != 1:
        raise ValueError(
            "conv_transpose with groups != 1 is not supported for 3D by MLX"
        )

    w = _emit_conv_transpose_weight(P, w_node, groups, ndim=ndim)
    x, bias = P.slot_map([x_node, bias_node])

    # Transpose input: channels-first -> channels-last
    ch_first_to_last = list(range(ndim + 2))
    ch_first_to_last = [0] + list(range(2, ndim + 2)) + [1]
    ch_last_to_first = [0, ndim + 1] + list(range(1, ndim + 1))

    _, tmp = P.make_tmp_slot()
    P.emit(
        TransposeNode(x=P.slot_to_tid(x), out=P.slot_to_tid(tmp), perm=ch_first_to_last)
    )

    if ndim == 1:
        P.emit(
            ConvTranspose1DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride=stride[0],
                padding=padding[0],
                dilation=dilation[0],
                output_padding=output_padding[0],
                groups=groups,
            )
        )
    elif ndim == 2:
        P.emit(
            ConvTranspose2DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride_h=stride[0],
                stride_w=stride[1],
                padding_h=padding[0],
                padding_w=padding[1],
                dilation_h=dilation[0],
                dilation_w=dilation[1],
                output_padding_h=output_padding[0],
                output_padding_w=output_padding[1],
                groups=groups,
            )
        )
    elif ndim == 3:
        P.emit(
            ConvTranspose3DNode(
                x=P.slot_to_tid(tmp),
                w=P.slot_to_tid(w),
                out=P.slot_to_tid(tmp),
                stride_d=stride[0],
                stride_h=stride[1],
                stride_w=stride[2],
                padding_d=padding[0],
                padding_h=padding[1],
                padding_w=padding[2],
                dilation_d=dilation[0],
                dilation_h=dilation[1],
                dilation_w=dilation[2],
                output_padding_d=output_padding[0],
                output_padding_h=output_padding[1],
                output_padding_w=output_padding[2],
                groups=groups,
            )
        )

    _emit_conv_bias(P, bias, tmp, ndim=ndim + 2)

    out = P.make_or_get_slot(n)
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(tmp), out=P.slot_to_tid(out), perm=ch_last_to_first
        )
    )
    return out


def _normalize_conv_param(val, ndim, default=0):
    """Normalize a conv parameter (stride/padding/etc.) to a list of length ndim."""
    if isinstance(val, int):
        return [val] * ndim
    if isinstance(val, list):
        if len(val) == 1:
            return val * ndim
        return val
    return [default] * ndim


@REGISTRY.register(target=[torch.ops.aten.convolution.default])
def _convolution_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.convolution.default — the unified convolution op.

    Args layout: convolution(input, weight, bias, stride, padding, dilation,
                             transposed, output_padding, groups)

    Conv ops without a handler decompose to this op. For example
    conv2d(padding="valid") arrives as convolution with zero padding, and
    padding="same" arrives as constant_pad_nd + convolution when one side needs
    more padding than the other. Grouped conv_transpose arrives here too.
    """
    raw_args = n.args
    x_node, w_node = raw_args[0], raw_args[1]
    bias_node = raw_args[2] if len(raw_args) > 2 else None
    transposed = raw_args[6] if len(raw_args) > 6 else False
    groups = raw_args[8] if len(raw_args) > 8 else 1

    x_meta = x_node.meta.get("val")
    if x_meta is None:
        raise ValueError("aten.convolution: input shape metadata required")
    ndim = len(x_meta.shape) - 2

    stride = _normalize_conv_param(raw_args[3] if len(raw_args) > 3 else 1, ndim, 1)
    padding = _normalize_conv_param(raw_args[4] if len(raw_args) > 4 else 0, ndim, 0)
    dilation = _normalize_conv_param(raw_args[5] if len(raw_args) > 5 else 1, ndim, 1)

    if not transposed:
        return _emit_conv(
            P, n, x_node, w_node, bias_node, stride, padding, dilation, groups, ndim
        )

    output_padding = _normalize_conv_param(
        raw_args[7] if len(raw_args) > 7 else 0, ndim, 0
    )

    return _emit_conv_transpose(
        P,
        n,
        x_node,
        w_node,
        bias_node,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
        ndim,
    )


@REGISTRY.register(target=[torch.ops.aten.conv_transpose1d.default])
def _conv_transpose1d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv_transpose1d: (input, weight, bias, stride, padding, output_padding, groups, dilation)."""
    require_args(n.args, 2, 8, "aten.conv_transpose1d")
    require_kwargs(P.kwargs(n), set(), "aten.conv_transpose1d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1

    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else 1, 1, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else 0, 1, 0)
    output_padding = _normalize_conv_param(n.args[5] if len(n.args) > 5 else 0, 1, 0)
    dilation = _normalize_conv_param(n.args[7] if len(n.args) > 7 else 1, 1, 1)

    return _emit_conv_transpose(
        P,
        n,
        x_node,
        w_node,
        bias_node,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
        ndim=1,
    )


@REGISTRY.register(target=[torch.ops.aten.conv_transpose2d.input])
def _conv_transpose2d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv_transpose2d: (input, weight, bias, stride, padding, output_padding, groups, dilation)."""
    require_args(n.args, 2, 8, "aten.conv_transpose2d")
    require_kwargs(P.kwargs(n), set(), "aten.conv_transpose2d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1

    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else [1, 1], 2, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else [0, 0], 2, 0)
    output_padding = _normalize_conv_param(
        n.args[5] if len(n.args) > 5 else [0, 0], 2, 0
    )
    dilation = _normalize_conv_param(n.args[7] if len(n.args) > 7 else [1, 1], 2, 1)

    return _emit_conv_transpose(
        P,
        n,
        x_node,
        w_node,
        bias_node,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
        ndim=2,
    )


@REGISTRY.register(target=[torch.ops.aten.conv_transpose3d.input])
def _conv_transpose3d_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.conv_transpose3d: (input, weight, bias, stride, padding, output_padding, groups, dilation)."""
    require_args(n.args, 2, 8, "aten.conv_transpose3d")
    require_kwargs(P.kwargs(n), set(), "aten.conv_transpose3d")
    x_node, w_node = n.args[0:2]
    bias_node = n.args[2] if len(n.args) > 2 else None
    groups = n.args[6] if len(n.args) > 6 else 1

    stride = _normalize_conv_param(n.args[3] if len(n.args) > 3 else [1, 1, 1], 3, 1)
    padding = _normalize_conv_param(n.args[4] if len(n.args) > 4 else [0, 0, 0], 3, 0)
    output_padding = _normalize_conv_param(
        n.args[5] if len(n.args) > 5 else [0, 0, 0], 3, 0
    )
    dilation = _normalize_conv_param(n.args[7] if len(n.args) > 7 else [1, 1, 1], 3, 1)

    return _emit_conv_transpose(
        P,
        n,
        x_node,
        w_node,
        bias_node,
        stride,
        padding,
        dilation,
        output_padding,
        groups,
        ndim=3,
    )


@REGISTRY.register(target=[torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar])
def _sub_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.sub.Tensor: a - alpha * b."""
    args = P.args(n)
    require_args(args, 2, 2, "aten.sub.Tensor")
    require_kwargs(P.kwargs(n), {"alpha"}, "aten.sub.Tensor")
    a, b = args
    # b and alpha take the output dtype, as int64 - 0.5 gives a float in eager.
    out_meta = n.meta.get("val")
    dtype = out_meta.dtype if out_meta is not None else torch.float32
    if not isinstance(b, Slot):
        b = emit_lifted_constant(P, b, dtype)
    alpha = P.kwargs(n).get("alpha", 1)
    if alpha != 1:
        alpha_slot = emit_lifted_constant(P, alpha, dtype)
        _, tmp = P.make_tmp_slot()
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(b),
                b=P.slot_to_tid(alpha_slot),
                out=P.slot_to_tid(tmp),
            )
        )
        b = tmp
    out = P.make_or_get_slot(n)
    P.emit(
        SubtractNode(
            a=P.slot_to_tid(a),
            b=P.slot_to_tid(b),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.relu.default])
def _relu_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.relu.default - rectified linear unit.

    ReLU(x) = max(x, 0), implemented using MaximumNode with a scalar zero.
    Uses broadcasting in maximum operation for efficiency.
    """
    args = P.args(n)
    require_args(args, 1, 1, "aten.relu")
    require_kwargs(P.kwargs(n), set(), "aten.relu")
    (x,) = args  # x is already a Slot

    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("Input tensor metadata not found for relu")
    dtype = x_meta.dtype

    zero_slot = emit_lifted_constant(P, 0.0, dtype)

    out = P.make_or_get_slot(n)
    P.emit(
        MaximumNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(zero_slot),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.leaky_relu.default])
def _leaky_relu_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.leaky_relu.default - leaky rectified linear unit.

    leaky_relu(x) = x          if x >= 0
                  = slope * x  otherwise

    Implemented as where(x >= 0, x, slope * x) so it stays correct for any
    negative_slope (including values > 1), matching eager PyTorch.
    """
    args = P.args(n)
    require_args(args, 1, 2, "aten.leaky_relu")
    require_kwargs(P.kwargs(n), set(), "aten.leaky_relu")

    x = args[0]
    negative_slope = _LEAKY_RELU_DEFAULT_NEGATIVE_SLOPE
    if len(args) > 1 and args[1] is not None:
        negative_slope = float(args[1])

    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("Input tensor metadata not found for leaky_relu")
    dtype = x_meta.dtype
    # Like eager, multiply float16 and bfloat16 by a float32 slope and round once.
    slope_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    zero_slot = emit_lifted_constant(P, 0.0, dtype)
    slope_slot = emit_lifted_constant(P, negative_slope, slope_dtype)

    _, cond_slot = P.make_tmp_slot()
    P.emit(
        GreaterEqualNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(zero_slot),
            out=P.slot_to_tid(cond_slot),
        )
    )

    _, scaled_slot = P.make_tmp_slot()
    P.emit(
        MultiplyNode(
            a=P.slot_to_tid(slope_slot),
            b=P.slot_to_tid(x),
            out=P.slot_to_tid(scaled_slot),
        )
    )
    if slope_dtype != dtype:
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(scaled_slot),
                out=P.slot_to_tid(scaled_slot),
                scalar_type=torch_dtype_to_scalar_type(dtype),
            )
        )

    out = P.make_or_get_slot(n)
    P.emit(
        WhereNode(
            condition=P.slot_to_tid(cond_slot),
            x=P.slot_to_tid(x),
            y=P.slot_to_tid(scaled_slot),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.elu.default])
def _elu_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.elu.default - exponential linear unit.

    elu(x) = scale * x                                   if x >= 0
           = scale * alpha * (exp(input_scale * x) - 1)  otherwise
    """
    args = P.args(n)
    require_args(args, 1, 4, "aten.elu")
    require_kwargs(P.kwargs(n), set(), "aten.elu")
    x = args[0]
    dtype = n.args[0].meta["val"].dtype
    if not dtype.is_floating_point:
        raise NotImplementedError(f"aten.elu on {dtype} is not supported")
    # Like eager, compute float16 and bfloat16 in float32 and round the result
    # once, and round each parameter to the compute dtype before alpha * scale.
    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    alpha = torch.tensor(float(args[1]) if len(args) > 1 else 1.0, dtype=compute_dtype)
    scale = torch.tensor(float(args[2]) if len(args) > 2 else 1.0, dtype=compute_dtype)
    input_scale = torch.tensor(
        float(args[3]) if len(args) > 3 else 1.0, dtype=compute_dtype
    )
    neg_coef = (alpha * scale).item()
    pos_coef = scale.item()
    neg_input_coef = input_scale.item()

    if compute_dtype != dtype:
        _, x_compute = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(x_compute),
                scalar_type=torch_dtype_to_scalar_type(compute_dtype),
            )
        )
        x = x_compute

    zero_slot = emit_lifted_constant(P, 0.0, compute_dtype)
    _, cond_slot = P.make_tmp_slot()
    # Like eager, take the linear branch at 0. That gives eager's sign of a
    # zero and keeps the NaN of 0 * inf out when alpha or input_scale is inf.
    P.emit(
        GreaterEqualNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(zero_slot),
            out=P.slot_to_tid(cond_slot),
        )
    )

    neg_in = x
    if neg_input_coef != 1.0:
        neg_input_coef_slot = emit_lifted_constant(P, neg_input_coef, compute_dtype)
        _, neg_in = P.make_tmp_slot()
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(neg_input_coef_slot),
                b=P.slot_to_tid(x),
                out=P.slot_to_tid(neg_in),
            )
        )
    _, neg_slot = P.make_tmp_slot()
    P.emit(Expm1Node(x=P.slot_to_tid(neg_in), out=P.slot_to_tid(neg_slot)))
    if neg_coef != 1.0:
        neg_coef_slot = emit_lifted_constant(P, neg_coef, compute_dtype)
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(neg_coef_slot),
                b=P.slot_to_tid(neg_slot),
                out=P.slot_to_tid(neg_slot),
            )
        )

    pos = x
    if pos_coef != 1.0:
        pos_coef_slot = emit_lifted_constant(P, pos_coef, compute_dtype)
        _, pos = P.make_tmp_slot()
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(pos_coef_slot),
                b=P.slot_to_tid(x),
                out=P.slot_to_tid(pos),
            )
        )

    out = P.make_or_get_slot(n)
    result = out
    if compute_dtype != dtype:
        _, result = P.make_tmp_slot()
    P.emit(
        WhereNode(
            condition=P.slot_to_tid(cond_slot),
            x=P.slot_to_tid(pos),
            y=P.slot_to_tid(neg_slot),
            out=P.slot_to_tid(result),
        )
    )
    if compute_dtype != dtype:
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(result),
                out=P.slot_to_tid(out),
                scalar_type=torch_dtype_to_scalar_type(dtype),
            )
        )
    return out


@REGISTRY.register(target=[torch.ops.aten._log_softmax.default])
def _log_softmax_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten._log_softmax.default - log of softmax.

    LogSoftmax(x, dim) = x - logsumexp(x, dim, keepdims=True)

    This is numerically stable because it avoids computing softmax
    (which can underflow to 0) followed by log (which gives -inf for 0).
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten._log_softmax")
    require_kwargs(P.kwargs(n), set(), "aten._log_softmax")
    x, dim, _half_to_float = args  # x is already a Slot

    # Create temporary slot for logsumexp output
    _, logsumexp_slot = P.make_tmp_slot()

    # Emit LogSumExpNode with keepdims=True
    P.emit(
        LogSumExpNode(
            x=P.slot_to_tid(x),
            axes=[dim],
            keepdims=True,
            out=P.slot_to_tid(logsumexp_slot),
        )
    )

    # Emit SubtractNode: x - logsumexp(x)
    out = P.make_or_get_slot(n)
    P.emit(
        SubtractNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(logsumexp_slot),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.constant_pad_nd.default])
def _constant_pad_nd_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.constant_pad_nd - pad with a constant value.

    PyTorch pad format: [left_0, right_0, left_1, right_1, ...]
    MLX pad_width format: [(before_0, after_0), (before_1, after_1), ...]

    Note: PyTorch pads in reverse order (last dimensions first).
    """
    args = P.args(n)
    require_args(args, 2, 3, "aten.constant_pad_nd")
    require_kwargs(P.kwargs(n), set(), "aten.constant_pad_nd")
    x_node, pad = args[0], args[1]
    value = args[2] if len(args) > 2 else 0

    if not isinstance(value, (int, float)):
        raise ValueError(
            f"aten.constant_pad_nd: constant value must be a scalar, got {type(value)}"
        )

    # Convert PyTorch pad format to MLX pad_width format
    # PyTorch: [left_D, right_D, left_D-1, right_D-1, ...]
    # MLX: [(before_0, after_0), (before_1, after_1), ..., (before_D, after_D)]
    if len(pad) % 2 != 0:
        raise ValueError(
            f"aten.constant_pad_nd: pad length must be even, got {len(pad)}"
        )

    x = P.slot_map([x_node])[0]
    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("Input tensor metadata not found for constant_pad_nd")

    ndim = len(x_meta.shape)
    num_pad_dims = len(pad) // 2

    if num_pad_dims > ndim:
        raise ValueError(
            f"aten.constant_pad_nd: trying to pad {num_pad_dims} dimensions "
            f"but input has only {ndim} dimensions"
        )

    # Build MLX pad_width: start with zeros for non-padded dims
    pad_width = []
    for _ in range(ndim - num_pad_dims):
        pad_width.extend([0, 0])  # No padding for these dimensions

    # Add padding for the padded dimensions (reverse order)
    for i in range(num_pad_dims - 1, -1, -1):
        left = pad[i * 2]
        right = pad[i * 2 + 1]
        pad_width.extend([left, right])

    out = P.make_or_get_slot(n)
    P.emit(
        PadNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            pad_width=[P.to_int_or_vid(v) for v in pad_width],
            mode="constant",
            constant_value=float(value),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.clamp.default, torch.ops.aten.clamp.Tensor])
def _clamp_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.clamp - clamp values to [min, max] range.

    clamp(input, min=None, max=None) -> Tensor

    Clamps all elements in input into the range [min, max].
    If min is None, there is no lower bound. If max is None, there is no upper bound.
    """
    args = P.args(n)
    require_args(args, 1, 3, "aten.clamp")
    require_kwargs(P.kwargs(n), set(), "aten.clamp")

    x = args[0]
    min_val = args[1] if len(args) > 1 else None
    max_val = args[2] if len(args) > 2 else None

    out_meta = n.meta.get("val")
    if out_meta is None:
        raise ValueError("Output tensor metadata not found for clamp")
    # The bounds take the output dtype, since eager clamps an int tensor with
    # min=0.5 as a float.
    dtype = out_meta.dtype

    out = P.make_or_get_slot(n)

    # Lift scalar bounds to 0-D constant tensors
    a_min_tid = None
    a_max_tid = None
    if min_val is not None:
        if isinstance(min_val, Slot) and min_val.id_type == IdType.Tensor:
            a_min_tid = P.slot_to_tid(min_val)
        else:
            a_min_tid = P.slot_to_tid(emit_lifted_constant(P, float(min_val), dtype))
    if max_val is not None:
        if isinstance(max_val, Slot) and max_val.id_type == IdType.Tensor:
            a_max_tid = P.slot_to_tid(max_val)
        else:
            a_max_tid = P.slot_to_tid(emit_lifted_constant(P, float(max_val), dtype))

    P.emit(
        ClipNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            a_min=a_min_tid,
            a_max=a_max_tid,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.hardtanh.default])
def _hardtanh_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.hardtanh by clamping input to [min_val, max_val]."""
    args = P.args(n)
    require_args(args, 1, 3, "aten.hardtanh")
    require_kwargs(P.kwargs(n), set(), "aten.hardtanh")

    x = args[0]
    min_val = float(args[1]) if len(args) > 1 else -1.0
    max_val = float(args[2]) if len(args) > 2 else 1.0

    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("Input tensor metadata not found for hardtanh")
    dtype = x_meta.dtype

    out = P.make_or_get_slot(n)
    P.emit(
        ClipNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            a_min=P.slot_to_tid(emit_lifted_constant(P, min_val, dtype)),
            a_max=P.slot_to_tid(emit_lifted_constant(P, max_val, dtype)),
        )
    )
    return out


@REGISTRY.register(
    target=[torch.ops.aten.expand.default, torch.ops.aten.expand_copy.default]
)
def _expand_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle expand: broadcasts dimensions of size 1 to larger sizes."""
    args = P.args(n)
    require_args(args, 2, 2, "aten.expand")
    require_kwargs(P.kwargs(n), set(), "aten.expand")
    x, size = args
    out = P.make_or_get_slot(n)

    shape_iovs = [P.to_int_or_vid(s) for s in size]
    P.emit(
        BroadcastToNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            shape=shape_iovs,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten._native_batch_norm_legit_no_training.default])
def _native_batch_norm_legit_no_training_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle batch norm inference (no training).

    Formula: output = (input - mean) / sqrt(var + eps) * weight + bias

    Args:
        input: [N, C, ...] tensor
        weight: [C] gamma parameter
        bias: [C] beta parameter
        running_mean: [C]
        running_var: [C]
        momentum: float (unused in inference)
        eps: float

    Returns:
        Tuple of (output, empty, empty) - save_mean and save_invstd are empty for no_training
    """
    args = P.args(n)
    require_args(args, 7, 7, "aten._native_batch_norm_legit_no_training")
    require_kwargs(P.kwargs(n), set(), "aten._native_batch_norm_legit_no_training")
    x = args[0]
    weight = args[1]  # gamma [C] - optional (None if affine=False)
    bias = args[2]  # beta [C] - optional (None if affine=False)
    mean = args[3]  # running_mean [C]
    var = args[4]  # running_var [C]
    # momentum = args[5] - not used in inference
    eps = args[6]  # epsilon

    # Get output slots (3 outputs: normalized, save_mean, save_invstd)
    output_slots = P.make_or_get_slots(n)
    out = output_slots[0]  # Main output

    # Get input ndim to determine reshape dimensions
    # For BatchNorm1d: input is [N, C, L] -> reshape params to [1, C, 1]
    # For BatchNorm2d: input is [N, C, H, W] -> reshape params to [1, C, 1, 1]
    input_node = n.args[0]
    input_ndim = len(input_node.meta["val"].shape)

    # Validate input dimensionality (only 3D and 4D supported)
    if input_ndim not in (3, 4):
        raise NotImplementedError(
            f"MLX batch norm handler only supports 3D (BatchNorm1d) and 4D (BatchNorm2d) inputs. "
            f"Got {input_ndim}D input."
        )

    def reshape_for_broadcast(slot, name_suffix):
        """Reshape a [C] tensor for broadcasting with input."""
        _, reshaped = P.make_tmp_slot()
        # Build shape: [1, -1] + [1] * (ndim - 2)
        shape = [P.to_int_or_vid(1), P.to_int_or_vid(-1)]
        for _ in range(input_ndim - 2):
            shape.append(P.to_int_or_vid(1))
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(slot),
                shape=shape,
                out=P.slot_to_tid(reshaped),
            )
        )
        return reshaped

    mean_reshaped = reshape_for_broadcast(mean, "mean")
    var_reshaped = reshape_for_broadcast(var, "var")

    # Step 1: x_centered = x - mean
    _, tmp_centered = P.make_tmp_slot()
    P.emit(
        SubtractNode(
            a=P.slot_to_tid(x),
            b=P.slot_to_tid(mean_reshaped),
            out=P.slot_to_tid(tmp_centered),
        )
    )

    # Step 2: var_eps = var + eps
    eps_slot = emit_lifted_constant(P, float(eps), torch.float32)
    _, tmp_var_eps = P.make_tmp_slot()
    P.emit(
        AddNode(
            a=P.slot_to_tid(var_reshaped),
            b=P.slot_to_tid(eps_slot),
            out=P.slot_to_tid(tmp_var_eps),
        )
    )

    # Step 3: inv_std = rsqrt(var_eps), written in place so MLX can donate the
    # var_eps buffer (unary, same shape/dtype).
    P.emit(RsqrtNode(x=P.slot_to_tid(tmp_var_eps), out=P.slot_to_tid(tmp_var_eps)))
    tmp_inv_std = tmp_var_eps

    # Step 4: x_normalized = x_centered * inv_std, written in place into the
    # full-size x_centered buffer (the donatable operand; inv_std broadcasts).
    P.emit(
        MultiplyNode(
            a=P.slot_to_tid(tmp_centered),
            b=P.slot_to_tid(tmp_inv_std),
            out=P.slot_to_tid(tmp_centered),
        )
    )
    tmp_normalized = tmp_centered

    # Step 5: x_scaled = x_normalized * weight (skip if weight is None, i.e. affine=False)
    if weight is not None:
        weight_reshaped = reshape_for_broadcast(weight, "weight")
        # In place into the full-size x_normalized buffer (weight broadcasts).
        P.emit(
            MultiplyNode(
                a=P.slot_to_tid(tmp_normalized),
                b=P.slot_to_tid(weight_reshaped),
                out=P.slot_to_tid(tmp_normalized),
            )
        )
    current_result = tmp_normalized

    # Step 6: out = current_result + bias (skip if bias is None, i.e. affine=False)
    if bias is not None:
        bias_reshaped = reshape_for_broadcast(bias, "bias")
        P.emit(
            AddNode(
                a=P.slot_to_tid(current_result),
                b=P.slot_to_tid(bias_reshaped),
                out=P.slot_to_tid(out),
            )
        )
    else:
        # No bias - just copy the result to output
        P.emit(
            IdCopyNode(
                x=P.slot_to_tid(current_result),
                out=P.slot_to_tid(out),
            )
        )

    # For no_training mode, outputs 1 and 2 (save_mean, save_invstd) are empty
    # They should already be allocated by make_or_get_slots but we don't write to them
    # PyTorch returns empty tensors for these in no_training mode

    return output_slots


@REGISTRY.register(target=[torch.ops.aten.where.self])
def _where_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle where: select from x or y according to condition.

    where(condition, x, y) returns elements from x where condition is True,
    and elements from y where condition is False.
    """
    args = P.args(n)
    require_args(args, 3, 3, "aten.where")
    require_kwargs(P.kwargs(n), set(), "aten.where")
    condition, x, y = args
    out = P.make_or_get_slot(n)

    P.emit(
        WhereNode(
            condition=P.slot_to_tid(condition),
            x=P.slot_to_tid(x),
            y=P.slot_to_tid(y),
            out=P.slot_to_tid(out),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.bitwise_not.default])
def _bitwise_not_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.bitwise_not - logical_not for bool, bitwise_invert for integers."""
    args = P.args(n)
    require_args(args, 1, 1, "aten.bitwise_not")
    require_kwargs(P.kwargs(n), set(), "aten.bitwise_not")
    x_meta = n.args[0].meta.get("val")
    out = P.make_or_get_slot(n)

    if x_meta is None or not hasattr(x_meta, "dtype"):
        raise NotImplementedError(
            "aten.bitwise_not requires known input dtype metadata for MLX lowering"
        )

    if x_meta.dtype == torch.bool:
        P.emit(
            LogicalNotNode(
                x=P.slot_to_tid(args[0]),
                out=P.slot_to_tid(out),
            )
        )
    elif x_meta.dtype in {
        torch.int32,
        torch.int64,
    }:
        P.emit(
            BitwiseInvertNode(
                x=P.slot_to_tid(args[0]),
                out=P.slot_to_tid(out),
            )
        )
    else:
        raise NotImplementedError(
            f"aten.bitwise_not on dtype {x_meta.dtype} is not supported for MLX lowering"
        )
    return out


@REGISTRY.register(target=[torch.ops.aten.scalar_tensor.default])
def _scalar_tensor_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Fill a 0-D tensor with the scalar in the output dtype."""
    args = P.args(n)
    kwargs = P.kwargs(n)
    require_args(args, 1, 1, "aten.scalar_tensor")
    require_kwargs(
        kwargs, {"dtype", "layout", "device", "pin_memory"}, "aten.scalar_tensor"
    )
    require_contiguous_format(
        layout=kwargs.get("layout"),
        op_name="aten.scalar_tensor",
    )
    scalar_value = args[0]

    out = P.make_or_get_slot(n)
    dtype = n.meta["val"].dtype
    P.emit(
        FullNode(
            out=P.slot_to_tid(out),
            shape=[],  # 0-D tensor (scalar)
            v=P.to_float_or_vid(scalar_value, dtype),
            scalar_type=torch_dtype_to_scalar_type(dtype),
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.tril.default])
def _tril_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.tril - extract lower triangular part of matrix.

    tril(input, diagonal=0) -> Tensor

    Returns the lower triangular part of the matrix, with all elements above
    the diagonal set to zero. The diagonal parameter controls which diagonal
    to consider: 0 = main diagonal, positive = above main, negative = below main.
    """
    args = P.args(n)
    require_args(args, 1, 2, "aten.tril")
    require_kwargs(P.kwargs(n), set(), "aten.tril")
    x = args[0]
    diagonal = args[1] if len(args) > 1 else 0

    out = P.make_or_get_slot(n)
    P.emit(
        TrilNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            k=diagonal,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.triu.default])
def _triu_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.triu - extract upper triangular part of matrix.

    triu(input, diagonal=0) -> Tensor

    Returns the upper triangular part of the matrix, with all elements below
    the diagonal set to zero. The diagonal parameter controls which diagonal
    to consider: 0 = main diagonal, positive = above main, negative = below main.
    """
    args = P.args(n)
    require_args(args, 1, 2, "aten.triu")
    require_kwargs(P.kwargs(n), set(), "aten.triu")
    x = args[0]
    diagonal = args[1] if len(args) > 1 else 0

    out = P.make_or_get_slot(n)
    P.emit(
        TriuNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            k=diagonal,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.round.default])
def _round_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.round - round elements to nearest integer.

    Note: round.decimals variant is not supported as it's not in Core ATen.
    """
    args = P.args(n)
    require_args(args, 1, 1, "aten.round")
    require_kwargs(P.kwargs(n), set(), "aten.round")
    x = args[0]
    out = P.make_or_get_slot(n)
    P.emit(RoundNode(x=P.slot_to_tid(x), out=P.slot_to_tid(out), decimals=0))
    return out


@REGISTRY.register(target=[torch.ops.aten.logsumexp.default])
def _logsumexp_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.logsumexp - log(sum(exp(x))) along axes."""
    args = P.args(n)
    require_args(args, 1, 3, "aten.logsumexp")
    require_kwargs(P.kwargs(n), set(), "aten.logsumexp")
    x = args[0]
    dim = args[1] if len(args) > 1 else None
    keepdim = args[2] if len(args) > 2 else False

    # Normalize dim to list
    if dim is None:
        axes = []
    elif isinstance(dim, int):
        axes = [dim]
    else:
        axes = list(dim)

    out = P.make_or_get_slot(n)
    P.emit(
        LogSumExpNode(
            x=P.slot_to_tid(x), out=P.slot_to_tid(out), axes=axes, keepdims=keepdim
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.var.correction, torch.ops.aten.var.dim])
def _var_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.var - variance of elements along axes."""
    args = P.args(n)
    require_args(args, 1, 2, "aten.var")
    require_kwargs(P.kwargs(n), {"correction", "keepdim"}, "aten.var")
    x = args[0]
    axes, _ = normalize_reduction_dim(args)

    # Get correction/ddof and keepdim from kwargs
    correction = n.kwargs.get("correction", None)
    keepdim = n.kwargs.get("keepdim", False)
    ddof = int(correction) if correction is not None else 1

    out = P.make_or_get_slot(n)
    P.emit(
        VarNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axes=axes,
            keepdims=keepdim,
            ddof=ddof,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.std.correction])
def _std_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.std - standard deviation of elements along axes."""
    args = P.args(n)
    require_args(args, 1, 2, "aten.std")
    require_kwargs(P.kwargs(n), {"correction", "keepdim"}, "aten.std")
    x = args[0]
    axes, _ = normalize_reduction_dim(args)

    correction = n.kwargs.get("correction", None)
    keepdim = n.kwargs.get("keepdim", False)
    ddof = int(correction) if correction is not None else 1

    out = P.make_or_get_slot(n)
    P.emit(
        StdNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axes=axes,
            keepdims=keepdim,
            ddof=ddof,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.max.default])
def _max_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.max.default - global max (reduce all axes)."""
    args = P.args(n)
    require_args(args, 1, 1, "aten.max")
    require_kwargs(P.kwargs(n), set(), "aten.max")
    x = args[0]

    out = P.make_or_get_slot(n)
    P.emit(MaxNode(x=P.slot_to_tid(x), out=P.slot_to_tid(out), axes=[], keepdims=False))
    return out


@REGISTRY.register(target=[torch.ops.aten.min.default])
def _min_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.min.default - global min (reduce all axes)."""
    args = P.args(n)
    require_args(args, 1, 1, "aten.min")
    require_kwargs(P.kwargs(n), set(), "aten.min")
    x = args[0]

    out = P.make_or_get_slot(n)
    P.emit(MinNode(x=P.slot_to_tid(x), out=P.slot_to_tid(out), axes=[], keepdims=False))
    return out


def _make_max_min_dim_handler(reduce_cls: Any, arg_cls: Any, op_name: str):
    """Create a handler for aten.max.dim / aten.min.dim: (values, indices) along dim."""

    def handler(P: MLXProgramBuilder, n: Node) -> Tuple[Slot, ...]:
        args = P.args(n)
        require_args(args, 2, 3, op_name)
        require_kwargs(P.kwargs(n), set(), op_name)
        x, dim = args[0], args[1]
        keepdim = args[2] if len(args) > 2 else False
        if n.args[0].meta["val"].dim() == 0:
            # MLX rejects any axis on a 0-D array.
            raise ValueError(f"{op_name} on a 0-D input is not supported")
        values, indices = P.make_or_get_slots(n)
        used = used_getitem_indices(n)
        if 0 in used:
            # On a tie of -0.0 and 0.0, MLX can return the other zero, while
            # eager returns x[indices].
            P.emit(
                reduce_cls(
                    x=P.slot_to_tid(x),
                    out=P.slot_to_tid(values),
                    axes=[dim],
                    keepdims=keepdim,
                )
            )
        if 1 in used:
            _, positions = P.make_tmp_slot()
            P.emit(
                arg_cls(
                    x=P.slot_to_tid(x),
                    out=P.slot_to_tid(positions),
                    axis=dim,
                    keepdims=keepdim,
                )
            )
            _emit_index_output(P, positions, indices, n.meta["val"][1].dtype)
        return values, indices

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (values and indices along a dim)."
    return handler


REGISTRY.register(target=[torch.ops.aten.max.dim])(
    _make_max_min_dim_handler(MaxNode, ArgmaxNode, "aten.max.dim")
)
REGISTRY.register(target=[torch.ops.aten.min.dim])(
    _make_max_min_dim_handler(MinNode, ArgminNode, "aten.min.dim")
)


@REGISTRY.register(target=[torch.ops.aten.argmax.default])
def _argmax_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.argmax - index of max element along axis."""
    args = P.args(n)
    require_args(args, 1, 3, "aten.argmax")
    require_kwargs(P.kwargs(n), set(), "aten.argmax")
    x = args[0]
    dim = args[1] if len(args) > 1 else None
    keepdim = args[2] if len(args) > 2 else False
    if dim is not None and n.args[0].meta["val"].dim() == 0:
        raise ValueError("aten.argmax with a dim on a 0-D input is not supported")

    _, positions = P.make_tmp_slot()

    if dim is None:
        # argmax without dim: flatten tensor to 1D, then argmax over axis 0
        # Result is a scalar index into the flattened tensor
        _, flat_slot = P.make_tmp_slot()

        # Get total number of elements from input shape
        x_meta = n.args[0].meta.get("val")
        if x_meta is None:
            raise ValueError("Input tensor metadata not found for argmax")
        numel = x_meta.numel()

        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(flat_slot),
                shape=[P.to_int_or_vid(numel)],
            )
        )
        P.emit(
            ArgmaxNode(
                x=P.slot_to_tid(flat_slot),
                out=P.slot_to_tid(positions),
                axis=0,
                keepdims=False,
            )
        )
        if keepdim:
            # PyTorch keeps every input dim as size 1.
            _, kept = P.make_tmp_slot()
            P.emit(
                ReshapeNode(
                    x=P.slot_to_tid(positions),
                    out=P.slot_to_tid(kept),
                    shape=[P.to_int_or_vid(1)] * x_meta.dim(),
                )
            )
            positions = kept
    else:
        P.emit(
            ArgmaxNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(positions),
                axis=dim,
                keepdims=keepdim,
            )
        )
    out = P.make_or_get_slot(n)
    _emit_index_output(P, positions, out, n.meta["val"].dtype)
    return out


def _emit_index_output(
    P: MLXProgramBuilder, positions: Slot, out: Slot, dtype: torch.dtype
) -> None:
    """Cast MLX's uint32 positions to PyTorch's index dtype.

    Without the cast, index math after the op (for example a subtraction)
    wraps around instead of going negative.
    """
    P.emit(
        AsTypeNode(
            x=P.slot_to_tid(positions),
            out=P.slot_to_tid(out),
            scalar_type=torch_dtype_to_scalar_type(dtype),
        )
    )


@REGISTRY.register(target=[torch.ops.mlx.sample.default])
def _sample_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Gumbel-max sampling: argmax(logits / temperature + gumbel_noise).

    Reproduces MLX's uniform -> gumbel -> argmax layering in the IR using the
    new RandomBitsNode plus existing elementwise nodes, so a sampled token id is
    produced on-device instead of returning the full logits tensor.

    temperature == 0 is greedy: an IfNode branches to a plain argmax(logits),
    skipping the sampling chain (so 0 is exact, not the small-epsilon approx).
    """
    args = P.args(n)
    require_args(args, 4, 5, "mlx.sample")
    require_kwargs(P.kwargs(n), set(), "mlx.sample")
    logits, temperature, top_k, top_p = args[0], args[1], args[2], args[3]
    seed = args[4] if len(args) > 4 and args[4] is not None else None

    temp_dt = n.args[1].meta["val"].dtype
    _, positions = P.make_tmp_slot()

    def emit_greedy():
        P.emit(
            ArgmaxNode(
                x=P.slot_to_tid(logits),
                out=P.slot_to_tid(positions),
                axis=-1,
                keepdims=False,
            )
        )

    def emit_sample():
        shape = emit_shape(P, n.args[0], logits)

        # Optional runtime seed: tensor -> SymInt (Vid) via ItemIntNode. Absent ->
        # leave RandomBitsNode.seed unset (MLX global RNG).
        seed_field = None
        if seed is not None:
            _, seed_val = P.make_tmp_value_slot()
            P.emit(ItemIntNode(x=P.slot_to_tid(seed), out=P.slot_to_vid(seed_val)))
            seed_field = P.slot_to_vid(seed_val)

        # uniform u in [0, 1): bits/uint32_max, clamped just below 1 (random.cpp:95)
        _, u = P.make_tmp_slot()
        P.emit(
            RandomBitsNode(out=P.slot_to_tid(u), shape=shape, width=4, seed=seed_field)
        )
        # u32 -> f32 in place (same itemsize, donatable), then divide/clamp in place.
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(u),
                out=P.slot_to_tid(u),
                scalar_type=torch_dtype_to_scalar_type(torch.float32),
            )
        )
        umax = emit_lifted_constant(P, 4294967295.0, torch.float32)
        P.emit(
            DivideNode(a=P.slot_to_tid(u), b=P.slot_to_tid(umax), out=P.slot_to_tid(u))
        )
        prev1 = emit_lifted_constant(
            P,
            float(torch.nextafter(torch.tensor(1.0), torch.tensor(0.0))),
            torch.float32,
        )
        P.emit(
            MinimumNode(
                a=P.slot_to_tid(u), b=P.slot_to_tid(prev1), out=P.slot_to_tid(u)
            )
        )
        # gumbel g = -log(-log(u)); whole chain stays fp32 (bf16 mis-ranks ties; clamp->1.0->+inf).
        # All links are single-use unary ops, so reuse one buffer in place.
        _, g = P.make_tmp_slot()
        P.emit(LogNode(x=P.slot_to_tid(u), out=P.slot_to_tid(g)))
        P.emit(NegNode(x=P.slot_to_tid(g), out=P.slot_to_tid(g)))
        P.emit(LogNode(x=P.slot_to_tid(g), out=P.slot_to_tid(g)))
        P.emit(NegNode(x=P.slot_to_tid(g), out=P.slot_to_tid(g)))

        # sample: argmax(logits / temperature + g) over the vocab axis, in float32
        _, logits_f = P.make_tmp_slot()
        P.emit(
            AsTypeNode(
                x=P.slot_to_tid(logits),
                out=P.slot_to_tid(logits_f),
                scalar_type=torch_dtype_to_scalar_type(torch.float32),
            )
        )
        # logits_f is single-use; divide in place. The result (scaled) is read
        # twice (softmax below and the final where), so this buffer must live
        # until then.
        P.emit(
            DivideNode(
                a=P.slot_to_tid(logits_f),
                b=P.slot_to_tid(temperature),
                out=P.slot_to_tid(logits_f),
            )
        )
        scaled = logits_f
        neg_inf = emit_lifted_constant(P, float("-inf"), torch.float32)

        # Top-k first, on scaled logits. Clip k to vocab size so the default
        # max-int sentinel selects every token.
        vocab_size = int(n.args[0].meta["val"].shape[-1])
        vocab = emit_lifted_constant(P, vocab_size, torch.int64)
        _, clipped_top_k = P.make_tmp_slot()
        P.emit(
            MinimumNode(
                a=P.slot_to_tid(top_k),
                b=P.slot_to_tid(vocab),
                out=P.slot_to_tid(clipped_top_k),
            )
        )
        _, top_k_val = P.make_tmp_value_slot()
        P.emit(
            ItemIntNode(x=P.slot_to_tid(clipped_top_k), out=P.slot_to_vid(top_k_val))
        )
        _, top_k_index = P.make_tmp_value_slot()
        P.emit(
            SubtractIntNode(
                a=P.to_int_or_vid(top_k_val),
                b=IntOrVid.from_literal(1),
                out=P.slot_to_vid(top_k_index),
            )
        )

        _, sorted_scaled = P.make_tmp_slot()
        P.emit(NegNode(x=P.slot_to_tid(scaled), out=P.slot_to_tid(sorted_scaled)))
        P.emit(
            SortNode(
                x=P.slot_to_tid(sorted_scaled),
                out=P.slot_to_tid(sorted_scaled),
                axis=-1,
            )
        )
        P.emit(
            NegNode(x=P.slot_to_tid(sorted_scaled), out=P.slot_to_tid(sorted_scaled))
        )
        _, top_k_thresh = P.make_tmp_slot()
        P.emit(
            TakeNode(
                x=P.slot_to_tid(sorted_scaled),
                index=P.to_int_or_vid_or_tid(top_k_index),
                out=P.slot_to_tid(top_k_thresh),
                axis=-1,
            )
        )
        P.emit(
            ExpandDimsNode(
                x=P.slot_to_tid(top_k_thresh),
                out=P.slot_to_tid(top_k_thresh),
                axis=-1,
            )
        )
        _, drop_k = P.make_tmp_slot()
        P.emit(
            LessNode(
                a=P.slot_to_tid(scaled),
                b=P.slot_to_tid(top_k_thresh),
                out=P.slot_to_tid(drop_k),
            )
        )
        _, top_k_scaled = P.make_tmp_slot()
        P.emit(
            WhereNode(
                condition=P.slot_to_tid(drop_k),
                x=P.slot_to_tid(neg_inf),
                y=P.slot_to_tid(scaled),
                out=P.slot_to_tid(top_k_scaled),
            )
        )
        scaled = top_k_scaled

        # Top-p nucleus mask on probabilities renormalized over the top-k set.
        # SortNode is ascending-only, so sort -probs for descending.
        # probs is read twice (neg_p below and the drop comparison), keep separate.
        _, probs = P.make_tmp_slot()
        P.emit(SoftmaxNode(x=P.slot_to_tid(scaled), out=P.slot_to_tid(probs), axis=-1))
        # neg_p -> sort -> neg are single-use; thread one buffer.
        _, sorted_p = P.make_tmp_slot()
        P.emit(NegNode(x=P.slot_to_tid(probs), out=P.slot_to_tid(sorted_p)))
        P.emit(
            SortNode(x=P.slot_to_tid(sorted_p), out=P.slot_to_tid(sorted_p), axis=-1)
        )
        # sorted_p is read three times below (cumsum, prefix subtract, kept where),
        # so stop reusing it here.
        P.emit(NegNode(x=P.slot_to_tid(sorted_p), out=P.slot_to_tid(sorted_p)))
        _, cum = P.make_tmp_slot()
        P.emit(CumsumNode(x=P.slot_to_tid(sorted_p), out=P.slot_to_tid(cum), axis=-1))
        # prefix = cum - sorted_p; cum is single-use, reuse it in place.
        P.emit(
            SubtractNode(
                a=P.slot_to_tid(cum),
                b=P.slot_to_tid(sorted_p),
                out=P.slot_to_tid(cum),
            )
        )
        prefix = cum
        # remove sorted tokens whose prefix mass already exceeds top_p (top-1: 0)
        _, remove = P.make_tmp_slot()
        P.emit(
            GreaterNode(
                a=P.slot_to_tid(prefix),
                b=P.slot_to_tid(top_p),
                out=P.slot_to_tid(remove),
            )
        )
        pos_inf = emit_lifted_constant(P, float("inf"), torch.float32)
        _, kept = P.make_tmp_slot()
        P.emit(
            WhereNode(
                condition=P.slot_to_tid(remove),
                x=P.slot_to_tid(pos_inf),
                y=P.slot_to_tid(sorted_p),
                out=P.slot_to_tid(kept),
            )
        )
        # threshold = smallest kept probability (per row)
        _, thresh = P.make_tmp_slot()
        P.emit(
            MinNode(
                x=P.slot_to_tid(kept),
                out=P.slot_to_tid(thresh),
                axes=[-1],
                keepdims=True,
            )
        )
        _, drop = P.make_tmp_slot()
        P.emit(
            LessNode(
                a=P.slot_to_tid(probs),
                b=P.slot_to_tid(thresh),
                out=P.slot_to_tid(drop),
            )
        )
        # masked = where(drop, -inf, scaled); then add gumbel noise in place.
        _, masked = P.make_tmp_slot()
        P.emit(
            WhereNode(
                condition=P.slot_to_tid(drop),
                x=P.slot_to_tid(neg_inf),
                y=P.slot_to_tid(scaled),
                out=P.slot_to_tid(masked),
            )
        )
        P.emit(
            AddNode(
                a=P.slot_to_tid(masked), b=P.slot_to_tid(g), out=P.slot_to_tid(masked)
            )
        )
        P.emit(
            ArgmaxNode(
                x=P.slot_to_tid(masked),
                out=P.slot_to_tid(positions),
                axis=-1,
                keepdims=False,
            )
        )

    # temperature == 0 -> greedy: IfNode branches to argmax(logits), skipping sampling.
    zero = emit_lifted_constant(P, 0.0, temp_dt)
    _, is_sampling = P.make_tmp_slot()
    P.emit(
        GreaterNode(
            a=P.slot_to_tid(temperature),
            b=P.slot_to_tid(zero),
            out=P.slot_to_tid(is_sampling),
        )
    )
    _, cond_val = P.make_tmp_value_slot()
    P.emit(ItemIntNode(x=P.slot_to_tid(is_sampling), out=P.slot_to_vid(cond_val)))
    emit_if_else(P, P.to_int_or_vid(cond_val), emit_sample, emit_greedy)
    out = P.make_or_get_slot(n)
    _emit_index_output(P, positions, out, n.meta["val"].dtype)
    return out


@REGISTRY.register(target=[torch.ops.aten.argmin.default])
def _argmin_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.argmin - index of min element along axis."""
    args = P.args(n)
    require_args(args, 1, 3, "aten.argmin")
    require_kwargs(P.kwargs(n), set(), "aten.argmin")
    x = args[0]
    dim = args[1] if len(args) > 1 else None
    keepdim = args[2] if len(args) > 2 else False
    if dim is not None and n.args[0].meta["val"].dim() == 0:
        raise ValueError("aten.argmin with a dim on a 0-D input is not supported")

    _, positions = P.make_tmp_slot()

    if dim is None:
        # argmin without dim: flatten tensor to 1D, then argmin over axis 0
        # Result is a scalar index into the flattened tensor
        _, flat_slot = P.make_tmp_slot()

        # Get total number of elements from input shape
        x_meta = n.args[0].meta.get("val")
        if x_meta is None:
            raise ValueError("Input tensor metadata not found for argmin")
        numel = x_meta.numel()

        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(flat_slot),
                shape=[P.to_int_or_vid(numel)],
            )
        )
        P.emit(
            ArgminNode(
                x=P.slot_to_tid(flat_slot),
                out=P.slot_to_tid(positions),
                axis=0,
                keepdims=False,
            )
        )
        if keepdim:
            # PyTorch keeps every input dim as size 1.
            _, kept = P.make_tmp_slot()
            P.emit(
                ReshapeNode(
                    x=P.slot_to_tid(positions),
                    out=P.slot_to_tid(kept),
                    shape=[P.to_int_or_vid(1)] * x_meta.dim(),
                )
            )
            positions = kept
    else:
        P.emit(
            ArgminNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(positions),
                axis=dim,
                keepdims=keepdim,
            )
        )
    out = P.make_or_get_slot(n)
    _emit_index_output(P, positions, out, n.meta["val"].dtype)
    return out


def _parse_pool_args(args, ndim, op_name, is_avg_pool=False):  # noqa: C901
    """Parse pooling op arguments, normalizing scalars to lists.

    ATen pooling signatures:
      max_pool{N}d_with_indices(input, kernel_size, stride, padding, dilation, ceil_mode)
      avg_pool{N}d(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)

    Extra args beyond (input, kernel_size, stride, padding) are accepted only
    when they match safe defaults:
      max_pool: dilation=1, ceil_mode=False
      avg_pool: ceil_mode=False, count_include_pad=True, divisor_override=None

    Returns (kernel_size, stride, padding) as lists of length ndim.
    """
    if is_avg_pool:
        require_args(args, 2, 7, op_name)
        # args[4] = ceil_mode (must be False)
        if len(args) > 4 and args[4]:
            raise ValueError(f"{op_name}: ceil_mode=True is not supported.")
        # args[5] = count_include_pad (must be True)
        if len(args) > 5 and not args[5]:
            raise ValueError(f"{op_name}: count_include_pad=False is not supported.")
        # args[6] = divisor_override (must be None)
        if len(args) > 6 and args[6] is not None:
            raise ValueError(f"{op_name}: divisor_override is not supported.")
    else:
        require_args(args, 2, 6, op_name)
        # args[4] = dilation (must be 1)
        if len(args) > 4:
            dilation = args[4]
            if isinstance(dilation, list):
                if any(d != 1 for d in dilation):
                    raise ValueError(
                        f"{op_name}: dilation != 1 is not supported, got {dilation}."
                    )
            elif dilation != 1:
                raise ValueError(
                    f"{op_name}: dilation != 1 is not supported, got {dilation}."
                )
        # args[5] = ceil_mode (must be False)
        if len(args) > 5 and args[5]:
            raise ValueError(f"{op_name}: ceil_mode=True is not supported.")

    kernel_size = args[1]
    if isinstance(kernel_size, int):
        kernel_size = [kernel_size] * ndim

    stride = args[2] if len(args) > 2 and args[2] else kernel_size
    if isinstance(stride, int):
        stride = [stride] * ndim
    if not stride:  # empty list means default to kernel_size
        stride = list(kernel_size)

    padding = args[3] if len(args) > 3 else [0] * ndim
    if isinstance(padding, int):
        padding = [padding] * ndim

    return list(kernel_size), list(stride), list(padding)


def _emit_pool_nd(
    P: MLXProgramBuilder,
    n: Node,
    ndim: int,
    reduce_node_cls: type,
    padding_value: float,
    kernel_size: List[int],
    stride: List[int],
    padding: List[int],
) -> Slot:
    """Emit IR nodes for N-dimensional pooling.

    Decomposes pooling into:
      Transpose (channels-first -> channels-last)
      -> Pad (if needed)
      -> Reshape+Transpose (fast path) or AsStrided (general path)
      -> Max/Mean reduction over kernel dims
      -> Transpose (channels-last -> channels-first)

    Works for 1D, 2D, and 3D pooling uniformly.

    Args:
        P: Program builder.
        n: FX graph node for the pooling op.
        ndim: Spatial dimensionality (1, 2, or 3).
        reduce_node_cls: MaxNode or MeanNode.
        padding_value: Padding fill value (-inf for max, 0 for avg).
        kernel_size: Kernel size per spatial dim, length ndim.
        stride: Stride per spatial dim, length ndim.
        padding: Padding per spatial dim, length ndim.

    Returns:
        Output Slot with shape [N, C, *out_spatial].
    """
    x_node = P.args(n)[0]
    (x,) = P.slot_map([x_node])
    meta_spatial = n.args[0].meta["val"].shape[2:]
    if len(meta_spatial) != ndim:
        raise ValueError(f"MLX pooling requires a batched rank-{ndim + 2} input.")
    batch, channels, *spatial = emit_shape(P, n.args[0], x)
    lit = IntOrVid.from_literal

    # 1. Transpose: channels-first [N, C, *spatial] -> channels-last [N, *spatial, C]
    to_cl = [0] + list(range(2, ndim + 2)) + [1]
    _, cur = P.make_tmp_slot()
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(cur),
            perm=to_cl,
        )
    )

    # 2. Pad spatial dims if needed
    spatial_padded = [
        emit_add_int(P, size, lit(2 * pad)) if pad else size
        for size, pad in zip(spatial, padding)
    ]
    if any(p > 0 for p in padding):
        pad_width = [0, 0]  # batch dim: no pad
        for p in padding:
            pad_width += [p, p]
        pad_width += [0, 0]  # channel dim: no pad
        P.emit(
            PadNode(
                x=P.slot_to_tid(cur),
                out=P.slot_to_tid(cur),
                pad_width=[P.to_int_or_vid(v) for v in pad_width],
                mode="constant",
                constant_value=padding_value,
            )
        )

    # 3. Sliding windows -> [N, *out_spatial, *kernel_size, C]
    can_fast_path = all(
        k == s and statically_known_true((size + 2 * pad) % k == 0)
        for size, pad, k, s in zip(meta_spatial, padding, kernel_size, stride)
    )

    if can_fast_path:
        # Fast path: reshape + transpose (no AsStridedNode needed).
        # [N, *spatial_padded, C]
        #   -> reshape [N, sp0//k0, k0, sp1//k1, k1, ..., C]
        #   -> transpose to gather output-spatial dims, then kernel dims, then C
        reshape_shape = [batch]
        for size, k in zip(spatial_padded, kernel_size):
            reshape_shape.extend((emit_floordiv(P, size, lit(k)), lit(k)))
        reshape_shape.append(channels)

        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(cur),
                out=P.slot_to_tid(cur),
                shape=reshape_shape,
            )
        )

        # Transpose: gather output-spatial (odd indices), then kernel (even indices after batch)
        # Reshaped tensor axes: [0=batch, 1=out0, 2=k0, 3=out1, 4=k1, ..., last=C]
        last = 2 * ndim + 1
        out_spatial_axes = list(range(1, last, 2))  # [1, 3, 5, ...]
        kernel_axes = list(range(2, last, 2))  # [2, 4, 6, ...]
        perm = [0] + out_spatial_axes + kernel_axes + [last]

        P.emit(
            TransposeNode(
                x=P.slot_to_tid(cur),
                out=P.slot_to_tid(cur),
                perm=perm,
            )
        )
    else:
        # General path: as_strided to create sliding window view.
        # Input layout: [N, *spatial_padded, C] (channels-last, row-major)
        elem_strides = [lit(1)]
        for size in reversed([*spatial_padded, channels]):
            elem_strides.append(emit_product(P, [elem_strides[-1], size]))
        elem_strides.reverse()

        # as_strided shape: [N, *out_spatial, *kernel_size, C]
        out_spatial = [
            emit_add_int(
                P,
                emit_floordiv(P, emit_sub_int(P, size, lit(k)), lit(s)),
                lit(1),
            )
            for size, k, s in zip(spatial_padded, kernel_size, stride)
        ]
        as_shape = [batch, *out_spatial, *map(lit, kernel_size), channels]

        # as_strided strides:
        #   batch:          elem_strides[0]
        #   out_spatial[i]: elem_strides[i+1] * stride[i]  (skip by pool stride)
        #   kernel[i]:      elem_strides[i+1]               (consecutive rows/cols)
        #   channel:        1
        spatial_strides = elem_strides[1:-1]
        output_strides = [
            emit_product(P, [elem_stride, lit(s)])
            for elem_stride, s in zip(spatial_strides, stride)
        ]
        as_strides = [elem_strides[0], *output_strides, *spatial_strides, lit(1)]

        P.emit(
            AsStridedNode(
                x=P.slot_to_tid(cur),
                out=P.slot_to_tid(cur),
                shape=as_shape,
                strides=as_strides,
                offset=0,
            )
        )

    # 4. Reduce over kernel dims (axes [ndim+1 .. 2*ndim])
    reduce_axes = list(range(ndim + 1, 2 * ndim + 1))
    _, reduced = P.make_tmp_slot()
    P.emit(
        reduce_node_cls(
            x=P.slot_to_tid(cur),
            out=P.slot_to_tid(reduced),
            axes=reduce_axes,
            keepdims=False,
        )
    )

    # 5. Transpose: channels-last [N, *out_spatial, C] -> channels-first [N, C, *out_spatial]
    to_cf = [0, ndim + 1] + list(range(1, ndim + 1))
    output_slots = P.make_or_get_slots(n)
    out = output_slots[0]
    P.emit(
        TransposeNode(
            x=P.slot_to_tid(reduced),
            out=P.slot_to_tid(out),
            perm=to_cf,
        )
    )
    return out


_POOL_OPS: List[Tuple[Any, int, type, float, str, bool]] = [
    # (target, ndim, reduce_cls, pad_value, op_name, returns_indices)
    (
        torch.ops.aten.max_pool1d.default,
        1,
        MaxNode,
        float("-inf"),
        "aten.max_pool1d",
        False,
    ),
    (
        torch.ops.aten.max_pool1d_with_indices.default,
        1,
        MaxNode,
        float("-inf"),
        "aten.max_pool1d_with_indices",
        True,
    ),
    (
        torch.ops.aten.max_pool2d_with_indices.default,
        2,
        MaxNode,
        float("-inf"),
        "aten.max_pool2d_with_indices",
        True,
    ),
    (
        torch.ops.aten.max_pool3d_with_indices.default,
        3,
        MaxNode,
        float("-inf"),
        "aten.max_pool3d_with_indices",
        True,
    ),
    (torch.ops.aten.avg_pool1d.default, 1, MeanNode, 0.0, "aten.avg_pool1d", False),
    (torch.ops.aten.avg_pool2d.default, 2, MeanNode, 0.0, "aten.avg_pool2d", False),
    (torch.ops.aten.avg_pool3d.default, 3, MeanNode, 0.0, "aten.avg_pool3d", False),
]


def _make_pool_handler(
    ndim: int,
    reduce_node_cls: type,
    padding_value: float,
    op_name: str,
    returns_indices: bool,
):
    """Create a handler for an N-dimensional pooling op."""

    is_avg = reduce_node_cls is MeanNode

    def handler(P: MLXProgramBuilder, n: Node) -> Slot:
        args = P.args(n)
        kernel_size, stride, padding = _parse_pool_args(
            args, ndim, op_name, is_avg_pool=is_avg
        )
        result = _emit_pool_nd(
            P, n, ndim, reduce_node_cls, padding_value, kernel_size, stride, padding
        )
        if not returns_indices:
            return result

    handler.__name__ = f"_{op_name.replace('.', '_')}_handler"
    handler.__doc__ = f"Handle {op_name} (table-driven pool op)."
    return handler


for _target, _ndim, _cls, _pad, _name, _indices in _POOL_OPS:
    REGISTRY.register(target=[_target])(
        _make_pool_handler(_ndim, _cls, _pad, _name, _indices)
    )


@REGISTRY.register(target=[torch.ops.torchao.dequantize_affine.default])
def _dequantize_affine_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle standalone torchao.dequantize_affine (not fused with linear/embedding).

    MLX's dequantize always operates along the last axis.  When the quantized
    dimension is not last (e.g. Conv2d with block_size=[1,32,1,1]), we permute
    the constant weight/scale/zero_point tensors at compile time so the
    quantized dim becomes last, emit the DequantizeNode, then emit a
    TransposeNode with the inverse permutation to restore the original layout.
    """
    parsed = parse_dequant_node(n)
    if parsed is None:
        raise NotImplementedError(
            f"dequantize_affine: unsupported quantization config at {n}"
        )
    (
        qdata_node,
        scale_node,
        zero_point_node,
        group_size,
        bits,
        out_dtype,
        quantized_dim,
    ) = parsed

    qdata_target, qdata = P.get_placeholder_target_and_tensor(qdata_node)
    zero_point_target, zero_point = P.get_placeholder_target_and_tensor(zero_point_node)
    scale_target, scale = P.get_placeholder_target_and_tensor(scale_node)

    if out_dtype is None:
        out_dtype = scale_node.meta["val"].dtype
    out_scalar_type = torch_dtype_to_scalar_type(out_dtype)

    ndim = qdata.ndim
    needs_permute = quantized_dim != ndim - 1

    if needs_permute:
        perm = list(range(ndim))
        perm.remove(quantized_dim)
        perm.append(quantized_dim)
        qdata = qdata.permute(perm).contiguous()
        scale = scale.permute(perm).contiguous()
        zero_point = zero_point.permute(perm).contiguous()

    # to_mlx_qparams expects 2D tensors; flatten N-D to 2D for packing,
    # then restore the (possibly permuted) leading dimensions afterward.
    permuted_shape = qdata.shape
    qdata_2d = qdata.reshape(-1, qdata.shape[-1])
    scale_2d = scale.reshape(-1, scale.shape[-1])
    zero_point_2d = zero_point.reshape(-1, zero_point.shape[-1])

    # torchao may quantize with a coarser group_size than MLX supports; repeat
    # scale/zero_point to the MLX-legal group_size (returned by parse_dequant_node).
    scale_2d, zero_point_2d, _ = regroup_affine_scales(
        scale_2d, zero_point_2d, qdata_2d.shape[-1], group_size
    )

    Q, B = to_mlx_qparams(qdata_2d, scale_2d, zero_point_2d, bits)

    leading_dims = permuted_shape[:-1]
    Q = Q.reshape(*leading_dims, Q.shape[-1])
    scale_nd = scale_2d.reshape(*leading_dims, scale_2d.shape[-1])
    if B is not None:
        B = B.reshape(*leading_dims, B.shape[-1])

    w = P.make_or_get_constant(f"{qdata_target}_to_packed", Q)
    scale_const = P.make_or_get_constant(f"{scale_target}_scale", scale_nd)
    biases = emit_quantized_biases(
        P, zero_point_target, scale, zero_point, bits, B, scale_const
    )

    if needs_permute:
        _, dequant_tmp = P.make_tmp_slot()
    else:
        dequant_tmp = P.make_or_get_slot(n)

    P.emit(
        DequantizeNode(
            w=P.slot_to_tid(w),
            scales=P.slot_to_tid(scale_const),
            out=P.slot_to_tid(dequant_tmp),
            biases=P.slot_to_tid(biases),
            group_size=group_size,
            bits=bits,
            mode="affine",
            dtype=out_scalar_type,
        )
    )

    if needs_permute:
        inv_perm = [0] * ndim
        for i, p in enumerate(perm):
            inv_perm[p] = i
        out = P.make_or_get_slot(n)
        P.emit(
            TransposeNode(
                x=P.slot_to_tid(dequant_tmp),
                out=P.slot_to_tid(out),
                perm=inv_perm,
            )
        )
    else:
        out = dequant_tmp

    return out


@REGISTRY.register(target=[torch.ops.aten.cumsum.default])
def _cumsum_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.cumsum - cumulative sum along an axis."""
    args = P.args(n)
    require_args(args, 2, 3, "aten.cumsum")
    require_kwargs(P.kwargs(n), {"dtype"}, "aten.cumsum")
    x = args[0]
    dim = args[1]

    out = P.make_or_get_slot(n)
    P.emit(
        CumsumNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.cummax.default])
def _cummax_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.cummax(x, dim) -> (values, indices).

    Only the values output is produced; MLX has no cumulative argmax, so a
    graph that consumes the indices is rejected rather than silently given an
    unfilled tensor.
    """
    if 1 in used_getitem_indices(n):
        raise ValueError("aten.cummax indices output (index 1) is not supported")

    args = P.args(n)
    require_args(args, 2, 2, "aten.cummax")
    require_kwargs(P.kwargs(n), set(), "aten.cummax")
    x = args[0]
    dim = args[1]

    output_slots = P.make_or_get_slots(n)
    if len(n.args[0].meta["val"].shape) == 0:
        # MLX rejects any axis on a 0-D array; cummax of a scalar is itself.
        P.emit(
            ContiguousNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(output_slots[0]),
            )
        )
        return output_slots

    P.emit(
        CummaxNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(output_slots[0]),
            axis=dim,
        )
    )
    return output_slots


@REGISTRY.register(target=[torch.ops.aten.stack.default])
def _stack_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.stack - stack tensors along a new axis."""
    args = P.args(n)
    require_args(args, 1, 2, "aten.stack")
    require_kwargs(P.kwargs(n), set(), "aten.stack")
    tensors_list = args[0]
    dim = args[1] if len(args) > 1 else 0

    out = P.make_or_get_slot(n)
    tensor_tids = [P.slot_to_tid(t) for t in tensors_list]
    P.emit(
        StackNode(
            tensors=tensor_tids,
            out=P.slot_to_tid(out),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.repeat_interleave.self_int])
def _repeat_interleave_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.repeat_interleave - repeat each element along an axis."""
    args = P.args(n)
    require_args(args, 2, 4, "aten.repeat_interleave")
    require_kwargs(P.kwargs(n), {"output_size"}, "aten.repeat_interleave")
    x = args[0]
    repeats = args[1]
    dim = args[2] if len(args) > 2 else None

    if dim is None:
        # Without dim, PyTorch repeats the elements of the flattened input.
        _, flat_slot = P.make_tmp_slot()
        P.emit(
            ReshapeNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(flat_slot),
                shape=[IntOrVid.from_literal(-1)],
            )
        )
        x = flat_slot
        dim = 0

    out = P.make_or_get_slot(n)
    P.emit(
        RepeatNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            repeats=P.to_int_or_vid(repeats),
            axis=dim,
        )
    )
    return out


@REGISTRY.register(target=[torch.ops.aten.sort.default])
def _sort_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.sort - sort elements along an axis.

    Returns (values, indices) as a tuple of output slots.
    """
    args = P.args(n)
    require_args(args, 1, 3, "aten.sort")
    require_kwargs(P.kwargs(n), set(), "aten.sort")
    x = args[0]
    dim = args[1] if len(args) > 1 else -1
    if len(args) > 2 and args[2]:
        # MLX sorts ascending only; reversing would order ties unlike PyTorch.
        raise NotImplementedError("aten.sort with descending=True is not supported")
    if n.args[0].meta["val"].dim() == 0:
        raise ValueError("aten.sort on a 0-D input is not supported")

    # torch.sort returns (values, indices) - 2 outputs
    output_slots = P.make_or_get_slots(n)
    values_slot, indices_slot = output_slots

    used = used_getitem_indices(n)

    if 0 in used:
        P.emit(
            SortNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(values_slot),
                axis=dim,
            )
        )
    if 1 in used:
        _, positions = P.make_tmp_slot()
        P.emit(
            ArgsortNode(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(positions),
                axis=dim,
            )
        )
        _emit_index_output(P, positions, indices_slot, n.meta["val"][1].dtype)

    return output_slots


@REGISTRY.register(target=[torch.ops.aten.argsort.default])
def _argsort_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.argsort - indices that sort elements along an axis."""
    args = P.args(n)
    require_args(args, 1, 3, "aten.argsort")
    require_kwargs(P.kwargs(n), set(), "aten.argsort")
    x = args[0]
    dim = args[1] if len(args) > 1 else -1
    if len(args) > 2 and args[2]:
        # MLX sorts ascending only; reversing would order ties unlike PyTorch.
        raise NotImplementedError("aten.argsort with descending=True is not supported")
    if n.args[0].meta["val"].dim() == 0:
        raise ValueError("aten.argsort on a 0-D input is not supported")

    _, positions = P.make_tmp_slot()
    P.emit(
        ArgsortNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(positions),
            axis=dim,
        )
    )
    out = P.make_or_get_slot(n)
    _emit_index_output(P, positions, out, n.meta["val"].dtype)
    return out


@REGISTRY.register(target=[torch.ops.aten.topk.default])
def _topk_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    """Handle aten.topk - top-k elements along an axis.

    Decomposes into: partition → slice → sort → reverse (for values)
                     argpartition → slice → gather → argsort → reverse → reorder (for indices)

    The reverse is skipped for largest=False, which returns ascending order.
    """
    args = P.args(n)
    require_args(args, 2, 5, "aten.topk")
    require_kwargs(P.kwargs(n), set(), "aten.topk")
    x = args[0]
    k = args[1]
    dim = args[2] if len(args) > 2 else -1
    largest = args[3] if len(args) > 3 else True

    output_slots = P.make_or_get_slots(n)
    values_slot, indices_slot = output_slots

    used = used_getitem_indices(n)

    # Get dim size from input metadata for forward slice stop
    x_meta = n.args[0].meta.get("val")
    if x_meta is None:
        raise ValueError("Input tensor metadata not found for topk")
    norm_axis = dim if dim >= 0 else dim + len(x_meta.shape)
    dim_size = x_meta.shape[norm_axis]

    k_val = P.to_int_or_vid(k)
    k_minus_one = emit_sub_int(P, k_val, IntOrVid.from_literal(1))
    if largest:
        # Partition at -k and keep the last k elements.
        neg_k = emit_sub_int(P, IntOrVid.from_literal(0), k_val)
        kth, start, stop = neg_k, neg_k, P.to_int_or_vid(dim_size)
        # Reverse slice: start=k-1, stop=-(k+1) on the k-sized sliced tensor
        rev_stop = emit_sub_int(P, neg_k, IntOrVid.from_literal(1))
    else:
        # Partition at k-1 and keep the first k elements.
        kth, start, stop = k_minus_one, IntOrVid.from_literal(0), k_val

    def emit_partition_and_slice(node_cls):
        """Emit partition/argpartition → slice the selected k elements."""
        _, part_tmp = P.make_tmp_slot()
        P.emit(
            node_cls(
                x=P.slot_to_tid(x),
                out=P.slot_to_tid(part_tmp),
                kth=kth,
                axis=dim,
            )
        )
        _, slice_tmp = P.make_tmp_slot()
        P.emit(
            SliceNode(
                x=P.slot_to_tid(part_tmp),
                out=P.slot_to_tid(slice_tmp),
                axis=P.to_int_or_vid(dim),
                start=start,
                stop=stop,
                step=1,
            )
        )
        return slice_tmp

    def emit_reverse(in_slot, out_slot):
        """Reverse a tensor along dim using slice with step=-1."""
        P.emit(
            SliceNode(
                x=P.slot_to_tid(in_slot),
                out=P.slot_to_tid(out_slot),
                axis=P.to_int_or_vid(dim),
                start=k_minus_one,
                stop=rev_stop,
                step=-1,
            )
        )

    if 0 in used:
        # partition → slice k → sort ascending → reverse to descending
        slice_tmp = emit_partition_and_slice(PartitionNode)
        sort_tmp = P.make_tmp_slot()[1] if largest else values_slot
        P.emit(
            SortNode(
                x=P.slot_to_tid(slice_tmp),
                out=P.slot_to_tid(sort_tmp),
                axis=dim,
            )
        )
        if largest:
            emit_reverse(sort_tmp, values_slot)

    if 1 in used:
        # argpartition → slice k → gather values → argsort → reverse → reorder
        idx_slice_tmp = emit_partition_and_slice(ArgPartitionNode)
        # Gather original values at the partitioned indices
        _, gathered_tmp = P.make_tmp_slot()
        P.emit(
            TakeAlongAxisNode(
                x=P.slot_to_tid(x),
                indices=P.slot_to_tid(idx_slice_tmp),
                out=P.slot_to_tid(gathered_tmp),
                axis=dim,
            )
        )
        # Argsort gathered values ascending → reverse → descending order
        _, order_tmp = P.make_tmp_slot()
        P.emit(
            ArgsortNode(
                x=P.slot_to_tid(gathered_tmp),
                out=P.slot_to_tid(order_tmp),
                axis=dim,
            )
        )
        if largest:
            _, rev_order_tmp = P.make_tmp_slot()
            emit_reverse(order_tmp, rev_order_tmp)
            order_tmp = rev_order_tmp
        # Apply the sorted order to indices
        _, positions = P.make_tmp_slot()
        P.emit(
            TakeAlongAxisNode(
                x=P.slot_to_tid(idx_slice_tmp),
                indices=P.slot_to_tid(order_tmp),
                out=P.slot_to_tid(positions),
                axis=dim,
            )
        )
        _emit_index_output(P, positions, indices_slot, n.meta["val"][1].dtype)

    return output_slots


@REGISTRY.register(target=[torch.ops.aten.flip.default])
def _flip_handler(P: MLXProgramBuilder, n: Node) -> Slot:
    args = P.args(n)
    require_args(args, 2, 2, "aten.flip")
    require_kwargs(P.kwargs(n), set(), "aten.flip")
    x, dims = args

    require_static_ints(dims, "dims", "aten.flip")

    out = P.make_or_get_slot(n)

    P.emit(
        FlipNode(
            x=P.slot_to_tid(x),
            out=P.slot_to_tid(out),
            axes=list(dims),
        )
    )

    return out


# ---------------------------------------------------------------------------
# In-place variants for ops with bespoke functional handlers (clamp, pow,
# activations). Each reuses its functional handler via a passthrough that
# aliases out == self when self is a dead temp (see
# _make_inplace_passthrough_handler). Registered last, after every functional
# handler above is defined. REINPLACEABLE_EXTRA_BASE_OVERLOADS feeds passes.py.
# elu is left out on purpose. The reinplace pass does not check what the
# delegate takes, so a reinplaceable op left on the CPU, such as a float64
# relu or exp, becomes relu_ or exp_, and the program fails to load because
# the CPU has no kernel for it.
# ---------------------------------------------------------------------------
REINPLACEABLE_EXTRA_BASE_OVERLOADS: List[Tuple[str, str]] = []
for _base, _overload in (
    ("clamp", "default"),
    ("clamp", "Tensor"),
    ("gelu", "default"),
    ("relu", "default"),
    ("leaky_relu", "default"),
    ("hardtanh", "default"),
    ("pow", "Tensor_Scalar"),
    ("pow", "Tensor_Tensor"),
):
    _func_aten = getattr(getattr(torch.ops.aten, _base), _overload, None)
    if _func_aten is None:
        continue
    _func_handler = REGISTRY._handlers.get(_func_aten)
    if _func_handler is None:
        continue
    _ip_edge = _derive_edge_inplace_overload(_func_aten)
    if _ip_edge is None:
        continue
    REGISTRY.register(target=[_ip_edge._op])(
        _make_inplace_passthrough_handler(_func_handler)
    )
    REINPLACEABLE_EXTRA_BASE_OVERLOADS.append((_base, _overload))
